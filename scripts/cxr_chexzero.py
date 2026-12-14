"""Stage CheXzero (rajpurkarlab/CheXzero, #318) as a `rebuild` model and check it.

    python scripts/cxr_chexzero.py TOKENS_JSON WEIGHTS_DIR STAGING_DIR

CheXzero is an ensemble of 10 CLIP ViT-B/32 models trained on MIMIC-CXR. Its weights are not
published by us: the model folder holds the graph, the weight map and the card, and a user
makes the weights from the 10 files of the authors (`tysirai models rebuild`). `TOKENS_JSON`
is the output of `scripts/cxr_chexzero_original.py tokens`; `WEIGHTS_DIR` holds the 10
checkpoints (`FILES`), whose SHA-256 must be those of `FILES`.

The script:

1. reads the 10 checkpoints with the shared safe loader, prefixes the tensor names of file `i`
   with `M<i>.` (files in sorted order, as the notebook of CheXzero sorts them), applies the
   weight map `RULES` (OpenAI CLIP names to transformers `CLIPModel` names, float32), and loads
   the result strictly into the graph (`cxr.CheXzeroPreprocess@1`, `cxr.CLIPPairsEnsemble@1`);
2. writes the folder `CheXzero-Ensemble-CXR` (`staged`): the graph, a fidelity set of 8
   synthetic images (`scripts/cxr_models.py`), the weight map and a `rebuild` card, without
   the weights;
3. runs `rebuild` on the folder and the 10 files, checks that it gives the same weights, and
   checks the rebuilt model against the fidelity set. Only then does the new folder replace
   the previous one; the rebuilt weights are kept in `CheXzero-Ensemble-CXR.rebuilt`.

Each checkpoint is parsed from the same bytes whose SHA-256 is checked.

`scripts/cxr_chexzero_original.py check` then runs the original code on the same images.

Built on: torch, safetensors, PyYAML, and `tysirai.models` (safe loading, remap, rebuild).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

NAME = "CheXzero-Ensemble-CXR"
COMMIT = "5c341db0fe0db2f663a2c136c7120a8b303f1d11"
FOLDER = "https://drive.google.com/drive/folders/1makFLiEMbSleYltaRxw81aBhEDMpVwno"
PAPER = (
    "Tiu et al., Expert-level detection of pathologies from unannotated chest X-ray images via "
    "self-supervised learning, Nature Biomedical Engineering, 2022 (rajpurkarlab/CheXzero)"
)
FILES = {  # file name: (Google Drive id, SHA-256), in sorted order
    "best_128_0.0002_original_15000_0.859.pt": (
        "1bGFF8e--30SLZzDhJAL0qLOLhsq5Ff-7",
        "620ee11d836f65104cd77c3764fd11ee787d709b0873ea58ca1acbf89c40c50c",
    ),
    "best_128_0.0002_original_8000_0.857.pt": (
        "1xmCrWThAhq7-nPB77Jgaft_KLYcPMuJ_",
        "c1ec95b173e8dcd007320e6c33c2ae29023f5f38efc208add99702150c0a72f7",
    ),
    "best_128_5e-05_original_22000_0.855.pt": (
        "1S1qkcx0XDW0CRUDvZvpt_kChCNZ3VM2E",
        "1e3ae7be8d92caf09aa101ab81840b39ee4b1cad3111522250800566834622bf",
    ),
    "best_64_0.0001_original_16000_0.861.pt": (
        "1YCV_8fHTBzMMX3DKzhsBLK4Czrp03ju-",
        "8f5f2679d205476b2e8f8c5112d010008b85ee3d17286cf4d301e50857282006",
    ),
    "best_64_0.0001_original_17000_0.863.pt": (
        "1UptppovinnBS7zl_5OvTj9v7UObCNllA",
        "ba3f39d6981c252148d7c3eff37979f2f28d29d193259eda06aaae6b5df596f5",
    ),
    "best_64_0.0001_original_35000_0.864.pt": (
        "1IEdILq06WgbVMBIz2DSyu8oDSJEGlSvh",
        "40ad37ea1933b6ae021a570d1a228e1b21ce1f7f4741348050766c365de214e9",
    ),
    "best_64_0.0002_original_23000_0.854.pt": (
        "1Q2klR1TE6-GxqTR9C8-r5Y3XxygtPRVt",
        "060d9743c5580b35ce42b602adc1a6dd8cd77e06055a0699584eb111757d9460",
    ),
    "best_64_5e-05_original_16000_0.858.pt": (
        "1ubtwzK0QPXJBMnRpab3pf1VLgOMqBwtA",
        "6af517141430a61ac4084d8d08cf77d713dda8386eb1bb4afa4ea621b3483a6b",
    ),
    "best_64_5e-05_original_18000_0.862.pt": (
        "1GmsTIzNbICY9yhcVgxUCxXz4dggwbT4F",
        "0bc03704af2c5db952d2b9f59af1d93b7baa58b2346c953abf556d00eeccf7dc",
    ),
    "best_64_5e-05_original_22000_0.864.pt": (
        "1P3D5qukxg3oX88LrAJwRb_03h59O9jdk",
        "567a2efbabc6a02370de6e18178afd22ee72d7e6f29a789db1535e5c798d6ae8",
    ),
}
M = r"nodes.clip.members.\1"
RULES: list[dict[str, Any]] = [
    {"split": {
        "match": r"M(\d+)\.(visual\.)?transformer\.resblocks\.(\d+)\.attn\.in_proj_(weight|bias)",
        "into": [rf"M\1.\2transformer.resblocks.\3.attn.{p}_proj.\4" for p in "qkv"],
        "dim": 0,
    }},
    {"rename": {"match": r"(.*)\.attn\.([qkv]_proj|out_proj)\.(weight|bias)",
                "to": r"\1.self_attn.\2.\3"}},
    {"rename": {"match": r"(.*)\.ln_([12])\.(weight|bias)", "to": r"\1.layer_norm\2.\3"}},
    {"rename": {"match": r"(.*)\.mlp\.c_fc\.(weight|bias)", "to": r"\1.mlp.fc1.\2"}},
    {"rename": {"match": r"(.*)\.mlp\.c_proj\.(weight|bias)", "to": r"\1.mlp.fc2.\2"}},
    {"rename": {"match": r"M(\d+)\.visual\.transformer\.resblocks\.(\d+)\.(.*)",
                "to": rf"{M}.vision_model.encoder.layers.\2.\3"}},
    {"rename": {"match": r"M(\d+)\.transformer\.resblocks\.(\d+)\.(.*)",
                "to": rf"{M}.text_model.encoder.layers.\2.\3"}},
    {"rename": {"match": r"M(\d+)\.visual\.class_embedding",
                "to": rf"{M}.vision_model.embeddings.class_embedding"}},
    {"rename": {"match": r"M(\d+)\.visual\.positional_embedding",
                "to": rf"{M}.vision_model.embeddings.position_embedding.weight"}},
    {"rename": {"match": r"M(\d+)\.visual\.conv1\.weight",
                "to": rf"{M}.vision_model.embeddings.patch_embedding.weight"}},
    {"rename": {"match": r"M(\d+)\.visual\.ln_pre\.(weight|bias)",
                "to": rf"{M}.vision_model.pre_layrnorm.\2"}},
    {"rename": {"match": r"M(\d+)\.visual\.ln_post\.(weight|bias)",
                "to": rf"{M}.vision_model.post_layernorm.\2"}},
    {"rename": {"match": r"M(\d+)\.visual\.proj", "to": rf"{M}.visual_projection.weight"}},
    {"rename": {"match": r"M(\d+)\.token_embedding\.weight",
                "to": rf"{M}.text_model.embeddings.token_embedding.weight"}},
    {"rename": {"match": r"M(\d+)\.positional_embedding",
                "to": rf"{M}.text_model.embeddings.position_embedding.weight"}},
    {"rename": {"match": r"M(\d+)\.ln_final\.(weight|bias)",
                "to": rf"{M}.text_model.final_layer_norm.\2"}},
    {"rename": {"match": r"M(\d+)\.text_projection", "to": rf"{M}.text_projection.weight"}},
    {"rename": {"match": r"M(\d+)\.logit_scale", "to": rf"{M}.logit_scale"}},
    {"transpose": {"match": r".*\.(visual|text)_projection\.weight"}},
    {"cast": {"match": ".*", "dtype": "float32"}},
]  # fmt: skip
"""The weight map: OpenAI CLIP names (prefixed `M<i>.`) to the `CLIPModel` of member `i`."""


def graph(tokens: list[list[int]]) -> dict:
    return {
        "schema": "graph/1",
        "task": "medical/classification/multilabel",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "cxr.CheXzeroPreprocess@1", "inputs": {"images": "images"}},
            "clip": {"type": "cxr.CLIPPairsEnsemble@1",
                     "args": {"tokens": tokens, "members": len(FILES)},
                     "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"multilabel:probs": "clip:probs"},
    }  # fmt: skip


def checkpoint(path: Path, sha256: str) -> dict[str, Any]:
    """The tensors of one checkpoint, parsed from the same bytes whose SHA-256 is checked."""
    from tysirai.models.safety import load_checkpoint_bytes

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != sha256:
        raise SystemExit(f"{path.name}: SHA-256 {digest}, not that of the release ({sha256})")
    return load_checkpoint_bytes(raw, path.name)


def build(tokens: list[list[int]], paths: list[Path]) -> Any:
    """The graph model with the weights of the 10 checkpoints (`paths`, in the order of `FILES`)."""
    from tysirai.core.model import GraphModel
    from tysirai.models.remap import WeightMap, apply_map

    wmap = WeightMap.parse({"schema": "weight-map/1", "rules": RULES})
    model = GraphModel(graph(tokens))
    wanted, loaded = set(model.executor.state_dict()), set()
    digests = [sha256 for _, sha256 in FILES.values()]
    for i, (path, sha256) in enumerate(zip(paths, digests, strict=True)):  # one file at a time
        original = {f"M{i}.{k}": v for k, v in checkpoint(path, sha256).items()}
        state = apply_map(original, wmap)  # every rule matches in each file
        unexpected = model.executor.load_state_dict(state, strict=False).unexpected_keys
        if unexpected:
            raise SystemExit(f"{path.name}: unexpected {unexpected}")
        loaded |= set(state)
    if loaded != wanted:
        raise SystemExit(f"missing {sorted(wanted - loaded)}")
    return model.eval()


def stage(tokens_json: str, weights: str, staging: str) -> None:
    from cxr_models import staged, synthetic_images  # scripts/cxr_models.py, next to this script

    from tysirai.core.model import WEIGHTS_NAME
    from tysirai.hosts.integrity import sha256_file
    from tysirai.models.cards import make_card
    from tysirai.models.fidelity import check_model, make_fidelity_set
    from tysirai.models.remap import MAP_NAME, rebuild
    from tysirai.packs.cxr import NIH14_FINDINGS

    info = json.loads(Path(tokens_json).read_text(encoding="utf-8"))
    if info["findings"] != list(NIH14_FINDINGS):
        raise SystemExit("the prompts are not in the order of the protocol")
    paths = [Path(weights) / name for name in FILES]
    model = build(info["tokens"], paths)
    root = Path(staging)
    root.mkdir(parents=True, exist_ok=True)
    # this run only: the weights made here, and the rebuilt ones to compare with them
    with (
        tempfile.TemporaryDirectory(dir=root, prefix=f"{NAME}.run-") as tmp,
        staged(root / NAME) as partial,
    ):
        work, rebuilt = Path(tmp) / "work", Path(tmp) / "rebuilt"
        work.mkdir()
        folder = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": synthetic_images()}, folder / "fidelity")
        (folder / "fidelity" / "classes.json").write_text(json.dumps(list(NIH14_FINDINGS)))
        (folder / WEIGHTS_NAME).replace(work / WEIGHTS_NAME)
        wmap = {"schema": "weight-map/1", "rules": RULES}
        (folder / MAP_NAME).write_text(yaml.safe_dump(wmap, sort_keys=False), encoding="utf-8")
        sources = [
            {
                "url": f"https://drive.google.com/file/d/{drive}",
                "sha256": sha256,
                "prefix": f"M{i}.",
            }
            for i, (drive, sha256) in enumerate(FILES.values())
        ]
        make_card(
            folder,
            name=f"tysirai/{NAME}",
            version="v1",
            kind="rebuild",
            licenses={
                "code": "Apache-2.0",
                "weights": "unknown",
                "training_data": "PhysioNet Credentialed Health Data License 1.5.0",
            },
            lineage={
                "paper": PAPER,
                "original_code": f"https://github.com/rajpurkarlab/CheXzero/tree/{COMMIT}",
                "original_weights": FOLDER,
                "training_data": [{"dataset": "MIMIC-CXR"}],
            },
            fidelity={"set": "fidelity", "tolerances": {"multilabel:probs": {"atol": 1e-5}}},
            rebuild={"method": "remap", "sources": sources, "map": MAP_NAME},
            notes=[
                "Zero-shot: CheXzero is trained on chest X-rays and their reports (MIMIC-CXR), "
                "not on the labels of NIH ChestX-ray14. Each finding is scored by the pair of "
                "prompts of the CheXzero notebook, '<finding>' and 'no <finding>', and the "
                "softmax over the pair of the two cosine similarities; the 10 models of the "
                "release are averaged, as the notebook averages them.",
                "The weights are not published here: they are made from the 10 files of the "
                "authors (tysirai models rebuild), whose SHA-256 the card records.",
                "The license of the weights is not stated; they are trained on MIMIC-CXR, "
                "whose data use agreement applies to the data.",
            ],
        ).save(folder)
        del model  # 10 CLIP models: free them before rebuild makes them again
        # verified before `staged` promotes the folder: a failure keeps the previous one
        made = rebuild(folder, paths, out=rebuilt)
        if sha256_file(made) != sha256_file(work / WEIGHTS_NAME):
            raise SystemExit("the rebuilt weights differ from the staged ones")
        _, report = check_model(str(folder), weights=rebuilt)
        if not report.ok:
            raise SystemExit(f"fidelity fails: {[r.detail for r in report.failures]}")
        kept = root / f"{NAME}.rebuilt"
        shutil.rmtree(kept, ignore_errors=True)
        rebuilt.replace(kept)
    print(NAME, root / NAME, "; rebuilt weights match, fidelity passes; weights in", kept)


if __name__ == "__main__":
    stage(*sys.argv[1:])
