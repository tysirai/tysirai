# Image classification

A classification dataset of the catalog and a timm architecture, from evaluation to training and back, with the public catalog alone. The example is CIFAR-10 and a ResNet-18; the nodes take any architecture of timm and any single-label dataset with a card and a protocol.

```bash
pip install "tysirai[vision,data,train]"
```

The protocols and benchmarks of this guide are in the catalog published with TysirAI 0.1.8; an earlier release pins an older catalog, and `tysirai catalog refresh` fetches that one again. There, set `TYSIRAI_CATALOG=tysirai/catalog` (the latest version) first.

## 1. The data

The card `tysirai/CIFAR-10@v1` names a parquet copy on the Hugging Face Hub at a pinned commit, with the SHA-256 of each file. Download it, then let TysirAI check and record it:

```bash
hf download uoft-cs/cifar10 --repo-type dataset --revision 0b2714987fa478483af9968de7c934580d0bb9a2 --local-dir data/cifar10
tysirai data scan data/cifar10
```

The two files are 137 MiB. The protocol `cls/cifar-10@v1` scores the 10,000 images of the test split with top-1 accuracy.

## 2. Evaluate a published model

```bash
tysirai evaluate tysirai/ResNet18-CIFAR-10@v1 --protocol cls/cifar-10@v1
```

`tysirai/ResNet18-CIFAR-10@v1` is a ResNet-18 trained by its authors (`edadaltocg/resnet18_cifar10`); its graph is `cls.ImagePreprocess@1` and `cls.HubTimmClassifier@1`, which loads the original weights from their repository at a pinned commit, so TysirAI keeps no second copy of them. It scores 94.98, the accuracy of its card (its authors selected the checkpoint on the test split). The board `cifar-10` ranks the published models.

## 3. Train your own

The files are in `examples/image-classification/` of the repository:

1. `resnet18-cifar.json`, the graph: `cls.ImagePreprocess@1` (the normalization of CIFAR-10 at 32 x 32) and `cls.TimmClassifier@1` with `model: resnet18`, `num_classes: 10` and `stem: cifar`, the first layers made for 32 x 32 images (a 3 x 3 convolution with stride 1 and no max pooling). Another architecture is another `model` name of timm (`convnext_tiny`, `vit_small_patch16_224`, ...); `stem: cifar` is for a ResNet or a DenseNet.
2. `resnet18-cifar10.yaml`, the recipe: the 50,000 training images, random crops with a padding of 4 and horizontal flips, SGD with momentum and a cosine schedule, 15 epochs of 128 images, from random weights.

```bash
tysirai train examples/image-classification/resnet18-cifar10.yaml --out runs/resnet18-cifar10
tysirai evaluate file://runs/resnet18-cifar10/model --protocol cls/cifar-10@v1
```

On one AMD Radeon RX 7900 XTX the training took 14 minutes and the model scored 91.22 on the test split. The recipe has no validation split, so the model of the last step is kept and the test split is not used to choose it.

`--set` changes a field for one run (`--set epochs=30 --set optimizer.lr=0.05`), and `tysirai sweep` trains several values ([training](training.md), Section 3.3). `init` starts from other weights: a TysirAI model, or a pinned file of the Hub ([training](training.md), Section 1).

## 4. Another dataset

A single-label dataset needs a card with a label layer and a protocol of the `multiclass` family that names its classes ([dataset cards](../reference/dataset-cards.md), [protocols](../reference/protocols.md)); `num_classes` of the graph is their number. The cards and protocols of CIFAR-100 and ImageNet-1K are in the catalog too (`cls/cifar-100@v1`, `cls/imagenet-1k@v1`).
