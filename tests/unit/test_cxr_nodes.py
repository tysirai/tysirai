"""The TorchXRayVision nodes of the chest X-ray pack, on synthetic inputs."""

from __future__ import annotations

import pytest
import torch

from tysirai.core.model import GraphModel
from tysirai.packs.cxr.nodes import (
    CropMean,
    DenseNet121,
    DenseNet121Crops,
    Findings,
    ResNet50,
    TenCrop,
    XRVPreprocess,
    op_norm,
)

pytest.importorskip("skimage")
pytest.importorskip("torchvision")


def test_preprocess_scales_averages_crops_and_resizes() -> None:
    images = torch.zeros(2, 3, 40, 30, dtype=torch.uint8)
    images[0] = 255  # white: 1024 everywhere
    images[1, 0] = 255  # one channel of three: the mean is (1024 - 1024 - 1024) / 3
    out = XRVPreprocess(size=16)(images=images)["pixels"]
    assert out.shape == (2, 1, 16, 16) and out.dtype == torch.float32
    assert torch.allclose(out[0], torch.full((1, 16, 16), 1024.0))
    assert torch.allclose(out[1], torch.full((1, 16, 16), -1024 / 3), atol=1e-3)


def test_preprocess_takes_the_centred_square() -> None:
    images = torch.zeros(1, 3, 20, 10, dtype=torch.uint8)
    images[:, :, :5] = 255  # the top rows are cut by the centred 10 x 10 crop
    out = XRVPreprocess(size=10)(images=images)["pixels"]
    assert torch.allclose(out, torch.full((1, 1, 10, 10), -1024.0))


def test_op_norm_maps_each_threshold_to_one_half_and_keeps_the_order() -> None:
    t = torch.tensor([0.2, 0.7], dtype=torch.float64)
    p = torch.tensor([[0.2, 0.7], [0.1, 0.35], [0.6, 0.85]], dtype=torch.float64)
    out = op_norm(p, t)
    assert torch.allclose(out[0], torch.tensor([0.5, 0.5], dtype=torch.float64))
    assert torch.allclose(out[1], torch.tensor([0.25, 0.25], dtype=torch.float64))
    assert torch.allclose(out[2], torch.tensor([0.75, 0.75], dtype=torch.float64))
    sweep = torch.linspace(0, 1, 101, dtype=torch.float64)[:, None].expand(-1, 2)
    assert (op_norm(sweep, t).diff(dim=0) >= 0).all()


def test_findings_picks_classes_in_order_and_calibrates() -> None:
    logits = torch.tensor([[0.0, 1.0, -2.0, 3.0]])
    raw = Findings(select=[3, 1])(logits=logits)
    assert torch.equal(raw["logits"], torch.tensor([[3.0, 1.0]]))
    assert torch.allclose(raw["probs"], torch.sigmoid(torch.tensor([[3.0, 1.0]])))
    t = [float(torch.sigmoid(torch.tensor(3.0))), 0.5]
    calibrated = Findings(select=[3, 1], thresholds=t)(logits=logits)["probs"]
    assert calibrated[0, 0].item() == pytest.approx(0.5)
    assert calibrated.dtype == logits.dtype and calibrated.device == logits.device
    for bad in (
        {"select": []},
        {"select": [1, 1]},
        {"select": [0], "thresholds": [0.5, 0.5]},
        {"select": [0], "thresholds": [1.0]},
    ):
        with pytest.raises(ValueError):
            Findings(**bad)


def test_a_densenet_graph_gives_one_probability_per_finding() -> None:
    torch.manual_seed(0)
    model = GraphModel(
        {
            "schema": "graph/1",
            "task": "medical/classification/multilabel",
            "inputs": {"images": "image"},
            "nodes": {
                "pre": {
                    "type": "cxr.XRVPreprocess@1",
                    "args": {"size": 64},
                    "inputs": {"images": "images"},
                },
                "net": {
                    "type": "cxr.DenseNet121@1",
                    "args": {"num_classes": 5},
                    "inputs": {"pixels": "pre:pixels"},
                },
                "head": {
                    "type": "cxr.Findings@1",
                    "args": {"select": [4, 0, 2]},
                    "inputs": {"logits": "net:logits"},
                },
            },
            "outputs": {"multilabel:probs": "head:probs"},
        }
    ).eval()
    with torch.no_grad():
        probs = model(images=torch.randint(0, 256, (2, 3, 70, 64), dtype=torch.uint8))
    assert probs["multilabel:probs"].shape == (2, 3)
    assert isinstance(model.executor.node("net"), DenseNet121)


def test_a_resnet50_of_one_channel_keeps_the_names_of_torchvision() -> None:
    torch.manual_seed(0)
    net = ResNet50(in_channels=1, num_classes=18).eval()
    state = net.state_dict()
    assert state["net.conv1.weight"].shape == (64, 1, 7, 7)  # the weights of TorchXRayVision
    assert state["net.fc.weight"].shape == (18, 2048) and "net.layer4.2.bn3.weight" in state
    with torch.no_grad():
        logits = net(pixels=torch.randn(2, 1, 64, 64))["logits"]
    assert logits.shape == (2, 18)


def test_ten_crops_are_those_of_torchvision_on_the_pil_image() -> None:
    from PIL import Image
    from torchvision import transforms

    g = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (2, 3, 40, 30), dtype=torch.uint8, generator=g)
    crops = TenCrop(size=24, crop=16)(images=images)["crops"]
    assert crops.shape == (2, 10, 3, 16, 16)
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    original = transforms.Compose([transforms.Resize(24), transforms.TenCrop(16)])
    for image, ours in zip(images, crops, strict=True):
        picture = Image.fromarray(image.permute(1, 2, 0).numpy())
        want = torch.stack([normalize(transforms.ToTensor()(c)) for c in original(picture)])
        assert torch.allclose(ours, want, atol=1e-6)
    with pytest.raises(ValueError, match="at most size"):
        TenCrop(size=16, crop=24)


def test_crops_run_through_the_densenet_and_their_probabilities_are_averaged() -> None:
    torch.manual_seed(0)
    crops = DenseNet121Crops(in_channels=3, num_classes=4).eval()
    single = DenseNet121(in_channels=3, num_classes=4).eval()
    assert single.load_state_dict(crops.state_dict()) is not None  # the same weight names
    x = torch.randn(2, 3, 3, 32, 32)
    with torch.no_grad():
        logits = crops(crops=x)["logits"]
        assert logits.shape == (2, 3, 4)
        assert torch.allclose(logits[1, 2], single(pixels=x[1, 2:3])["logits"][0], atol=1e-5)
    probs = CropMean()(logits=logits)["probs"]
    assert torch.allclose(probs, torch.sigmoid(logits).mean(1))
