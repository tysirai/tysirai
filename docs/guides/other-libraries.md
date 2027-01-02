# Models and datasets of other libraries

An image classifier, an image encoder or a vision-language model of `transformers`, and an image model of `timm`, loads from its own repository on Hugging Face. So does a dataset that `datasets` can read. Nothing is converted or uploaded, and no code of a repository is run. This page goes from a dataset and a model of other people to a score, a stack and a saved folder.

```bash
pip install "tysirai[vision,vlm,data]"
```

## 1. Load a model

```python
import tysirai

name = "amunchet/vit-base-beans@379ef5ef039e0c5437807793d70171c37975a5f9"
model = tysirai.load(name)
```

The part after `@` is the full commit of the repository. Without it, the newest commit is taken, and a warning gives the name to write. The images are prepared as the files of the repository say, with the code of the library. The outputs, `task="features"` for an encoder, and the rules for names are in [Using a published model](../start/using-models.md), Section 6; vision-language models are in [their guide](vlm.md), Section 1.1.

### 1.1 Embeddings of CLIP and SigLIP

```python
name = "openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
model = tysirai.load(name, task="features")
out = model(images=[image], texts=["a cat", "a dog on the grass"])
cosine = out["images"] @ out["texts"].T  # (1, 2)
```

1. Each embedding has the length 1, so the product of two is their cosine. Either input may be left out: `model(texts=[...])` gives `texts` only.
2. The texts are prepared as in the training of the model. SigLIP reads every text padded to its full length of 64 tokens; padded to the longest text of the batch, as is common for CLIP, it gives other embeddings and no error.
3. When the tokenizer settings of a repository ask for lower case (`do_lower_case`), the texts are read in lower case. This matters for SigLIP 2: [the demo of its original code](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/image_text/SigLIP2_demo.ipynb) does the same, and the tokenizer that its repository names ignores the setting. So a text with capital letters has another embedding than in a plain call of `transformers`. For `siglip2-base-patch16-224` and "A Photo Of A Dog" the cosine of the two embeddings is 0.847; for "a photo of a dog" they are equal.
4. A text that is longer than the model reads (77 tokens for CLIP, 64 for SigLIP) is an error and is not cut.

## 2. Open a dataset

```python
data = tysirai.open_dataset(
    "AI-Lab-Makerere/beans@27aa014ce09b193e1a6f58112d4a66e0eddb69c5", download=True
)
print(data.splits)  # {'train': 1034, 'validation': 133, 'test': 128}
image = data.split("validation", fields=["image"])[0]["image"]  # a PIL image
```

The dataset (180 MB) is photos of bean leaves with one of three labels. It gets a draft card with the license that its page names; read its terms before you share the files. A dataset with several subsets needs `subset`, and a table without an image column needs `inputs` ([Open, divide and share](your-dataset.md)).

## 3. Evaluate

A protocol says which samples are scored, and how:

```python
classes = list(data.card.layers["labels"].values)
protocol = data.new_protocol(
    "top1@v1",
    task="image-classification",
    split="validation",
    inputs={"images": "image"},
    target="labels",
    prediction="cls:probs",
    metrics=["accuracy"],
    classes=classes,
)
protocol.save()
run = tysirai.evaluate(name, "AI-Lab-Makerere/beans/top1@v1")
```

The accuracy is 98.50, the value on the page of the model. The command is:

```bash
tysirai evaluate amunchet/vit-base-beans@379ef5ef039e0c5437807793d70171c37975a5f9 --protocol AI-Lab-Makerere/beans/top1@v1
```

The classes of the model are matched with those of the protocol by name, before the first image, and a class of the protocol without a match stops the evaluation. For other names, or a model without names, give `classes` ([Evaluation](evaluation.md), Section 8). TysirAI does not know the training data of such a model, so it cannot say whether the scored images were used for training.

## 4. Use it in a stack

The model fills a slot like a published one:

```python
stack = tysirai.build(
    {
        "schema": "graph/1",
        "task": "image-classification",
        "inputs": {"images": "image"},
        "slots": {
            "leaf": name,
            "scene": "microsoft/resnet-50@34c2154c194f829b11125337b98c8f5f9965ff19",
        },
        "nodes": {
            "leaf": {"type": "graph", "source": "${leaf}", "inputs": {"images": "images"}},
            "scene": {"type": "graph", "source": "${scene}", "inputs": {"images": "images"}},
        },
        "outputs": {"leaf:probs": "leaf:cls:probs", "scene:label": "scene:cls:label"},
    }
)
```

## 5. Save it

```python
model.save_pretrained("leaf")  # the weights stay in their repository
model.save_pretrained("leaf-full", full=True)  # with the weights: loads without network
again = tysirai.load("file://leaf-full")
```

Both forms check the SHA-256 of the weights when they load. The folder gets a draft card; complete it before you publish the model ([Using a published model](../start/using-models.md), Section 6).

## 6. What was checked

Each model was compared with its original library on the same four images, alone and in one batch:

| Model | Output | Largest difference |
|---|---|---|
| `google/vit-base-patch16-224` | logits | 0 |
| `microsoft/resnet-50` | logits | 0 |
| `microsoft/swin-tiny-patch4-window7-224` | logits | 0 |
| `facebook/dinov2-base` | features | 0 |
| `timm/resnet18.a1_in1k` | logits | 0 |
| `timm/mobilenetv3_small_100.lamb_in1k` | logits | 2.1e-5 |
| `timm/vit_small_patch14_dinov2.lvd142m` | features | 0 |
| `HuggingFaceTB/SmolVLM-256M-Instruct` | answers | the same text |
| `openai/clip-vit-base-patch32` | embeddings | 6.0e-8 |
| `google/siglip-base-patch16-224` | embeddings | 0 |
| `google/siglip2-base-patch16-224` | embeddings | 0 |

The last three models were compared on four other images and four texts of 1 to 14 words in lower case, with the full padding of SigLIP in both. Padded to the longest text only, the values of `siglip-base-patch16-224` change by up to 0.31.

The image models ran on the CPU in float32, and the vision-language model on a GPU in bfloat16. Another device or version of a library can change the last digits.

`microsoft/resnet-50` was also evaluated on the 50,000 validation images of ImageNet-1K, on a GPU. The accuracy is 80.138 with TysirAI and 80.144 with `transformers`, and 49,996 predictions are the same. The other four are photos with a rotation in their EXIF data: TysirAI turns such a photo ([Data](data.md)), and the script with `transformers` did not.

The datasets `ylecun/mnist`, `openai/gsm8k` (both subsets) and `scikit-learn/iris` were compared with their files: the samples and labels are the same. Of MNIST, every 20th image was compared.

## 7. Limits

1. An image model whose only weights are one `pytorch_model.bin` loads too. This is a pickle file, which can hold code: it is scanned and read without running it. Refused are a file that does not pass, a file above 4 GiB, and weights in several pickle files. A vision-language model needs `safetensors`.
2. A model or a dataset that needs the code of its repository is refused, and so is a quantized model and a folder with an adapter.
3. Detection and segmentation models do not load by name. CLIP and SigLIP give embeddings only (Section 1.1), and the variant of SigLIP 2 for images of any size (`naflex`) is not supported.
4. Most models of `timm` do not give the names of their classes, so they are evaluated with `--classes same-order` or a file.
5. A vision-language model is saved without its weights only (`full=True` is refused).
