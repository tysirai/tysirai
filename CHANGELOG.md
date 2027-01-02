# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2027-01-02

A release about data: a dataset is an object in Python, it can be divided into folds, and new
protocols and own datasets are made without writing a card by hand. Models and datasets of other
libraries open by their name. Dataset cards have a new format, with only what the authors released.
Trainings validate more often, stop early and handle rare classes. ldb0071 wrote 16 of the pull
requests of this release and reported many of the faults that it corrects.

### Upgrade notes

- **Sensitive labels.** A protocol or a recipe whose model input is a sensitive label, or is made
  from one, is refused until `allow_sensitive` names the label (#1093).
- **Changed files.** A copy of a dataset with a changed table of labels, README or license text is
  refused when a split is read (#1054), and a scan does not call its splits complete any more
  (#1070).
- **Joined datasets.** Datasets whose cards give other names to the values of a label are joined only
  when `mix` names the label (#1055).
- `validate`, `check_stack` and `preview` of `tysirai.core` refuse a graph with unregistered classes,
  unless `trust_code=True` (#1127).
- `register_input_type` refuses a name that is taken. Before, it replaced the type without a message
  (#1138).
- A `uint8` value does not pass for an `int64` port in an evaluation any more (#1131).
- The local registry of datasets is `registry.sqlite`. A `data.json` is moved at the first use. The
  old file stays, and an older TysirAI on the same computer does not see later scans (#1067).
- The cache of frozen nodes has new files. The old `prefix-<key>.npz` files are not read any more and
  can be deleted (#1030).
- A request body of the HTTP API has to be `application/json`; another type gives 415 (#1201).
- The extra `data` needs scikit-learn 1.8 (#1056).
- TysirAI 0.1.9 and older cannot read `tysirai/catalog@v14`. 0.1.6 to 0.1.9 keep the catalog of their
  release by default. If `catalog` is set to `tysirai/catalog`, the latest version, upgrade TysirAI
  or pin the catalog of your release: `@v10` for 0.1.6, `@v11` for 0.1.7, `@v12` for 0.1.8 and
  `@v13` for 0.1.9. 0.1.5 and older take the latest version by default: upgrade them.

### Added

- Datasets as objects (#1056):
  - `tysirai.open_dataset` gives the splits, fields, protocols and files of a dataset. A split can be
    filtered, mapped, grouped, augmented and read in batches, with only the fields that were asked.
  - Folds by a rule (k folds, holdout, leave one out), saved as a benchmark. `tysirai runs folds`
    joins one model per fold.
  - Protocols made, checked, saved and exported from Python.
  - Own datasets from files (`tysirai data init`), from a `datasets.Dataset` or from Hugging Face,
    and `tysirai data publish`.
  - Suites: the average of several protocols.
  - One protocol over several datasets, with one score for each and a training set without identical
    copies of the test photos (#1154).
- Models and datasets of other libraries, with the guide `docs/guides/other-libraries.md` (#1221):
  - `tysirai.load` opens image models of `transformers` and `timm` by their name and commit, without
    a conversion. No code of a repository is run (#1172, #1198).
  - Vision-language models of `transformers` by name, with `vlm.External@3` (#1205).
  - Image models whose only weights are `pytorch_model.bin`: the file is scanned and read by the
    restricted loader of PyTorch (#1220).
  - An evaluation matches the classes of such a classifier with those of the protocol by name, or
    with `classes` and `--classes`, and a board names it in `outside` (#1206).
  - `tysirai models save` keeps such a model as a folder, with a draft card (#1204).
  - `tysirai.open_dataset` opens a dataset of Hugging Face by its name, and `subset` chooses one of
    its configurations (#1207).
- Dataset cards:
  - `dataset-card/3`, with only what the authors released, a folder tree that reads the labels, and
    the protocols beside the card, also for boxes and for several labels per image (#1028, #1036,
    #1080, #1132). It is for datasets of image folders.
  - `tysirai data download`, `extract`, `show`, `audit` and `scan --protocol` (#1028).
  - `tysirai/catalog@v14` has new cards for AFAD, B3FD, FairFace, IMDB-WIKI, LAGENDA, MegaAge,
    MegaAge-Asian and UAGD, and a version 2 with the list of all files for APPA-REAL, AgeDB, CACD,
    FG-NET, IMDB-Clean, NCT-CRC-HE, NIH-ChestXray14, UTKFace and WIDER-FACE. AgeDB and FG-NET have
    no download address, and the photos of CACD have none any more.
  - `removed.tsv` lists samples that must not be used any more. They are left out, and a run records
    it (#1114).
  - The record of a check of a dataset against its original files (#1020).
- Training:
  - `validate_every` validates every N steps or at a part of an epoch, `data.val_limit` limits the
    rows, and several processes share the work (#1136).
  - `stop_early` ends a run by its validation, and `checkpoint_minutes` saves after a time (#1140).
  - `checkpoint_keep` deletes old checkpoints (#1014).
  - The schedules `step`, `one_cycle` and `cosine` with `restarts` (#1175).
  - `class_weight` and `sample: balanced` for rare classes, and the metric `balanced_accuracy` in
    `select` (#1038).
  - Generative models with a class: `objective.condition` and `drop_condition` in a recipe, and
    `tysirai sample --condition` and `--guidance` (#1053). `tysirai sample` also takes a training
    checkpoint (#1029).
  - `freeze_cache` limits the cache of frozen nodes, which is on the disk now (#1030).
  - A sweep ranks its configurations and can draw them at random (#1037).
  - A probe can choose `C` with `folds` of all training rows (#1032).
  - A warning when a run waits for its data (#1173), and `train --check` says how many rows `ids`
    keeps (#1126).
- Evaluation:
  - Results per group of samples, for example per hospital or age, with `groups_by` in a `protocol/2`
    file (#1035).
  - `tysirai runs combine` makes an ensemble from the predictions of runs (#1034).
  - `accuracy@cov80`, `coverage@err5`, `aurc` and `augrc` for a model that may leave out unsure
    samples (#1033).
  - `coco_ap`, `coco_ap50`, `coco_ap75` and `coco_ar100` for detection (#1039).
  - `tar@far0.1`, `tar@far0.01`, `tar@far0.001`, `min_dcf@0.01` and `min_dcf@0.05` for verification,
    with their intervals (#1010).
  - `vlm.YesNoScore@2` and `vlm.ChoiceScore@2` record how much probability the counted answers hold
    (#1009).
  - A metric card may have the unit `mm`, `m`, `degrees`, `ms` or `dB`. Its values are shown as they
    are, with the symbol in the head of the column (#1143).
- Models:
  - `tysirai export MODEL --to layers` writes every operation of a model with its weights and
    settings, and checks the file by building the network again (#1135, #1139).
  - One repository can hold several builds of a model (`torch`, `jax`, `tensorflow`, `keras`, `onnx`,
    `tflite`) with the card `model-card/4`. `backend=` and `--backend` choose one, and only its files
    are downloaded (#1145, #1218). TysirAI 0.1.9 and older cannot read such a model, and none is
    published yet.
  - `onnx.Network@1` and `tflite.Network@1` run a network from a file of the model folder, on the CPU
    (#1151).
  - `tysirai export` finds the end of the network when the decoder reads several values (#1146).
  - A node can keep files of its own in the model folder (#1141).
  - `tysirai/YuNet-FaceDet@v2` and `tysirai/YuNet-FaceCrop@v1` (#1027).
- `array.Prepare@1` fills missing cells and scales the values of arrays (#1018).
- Packages can register a unit of work (#1138).

### Changed

- A board ranks the run of the default build of a model, and leaves out a run of another build with a
  reason (#1151).
- Arrays in parquet columns are read about ten times faster (2.7 ms in place of 27.3 ms for an array
  of 480 x 640) (#1019). Very small arrays are 1 to 2 ms per batch slower.
- Only the frames that a graph keeps are turned into pixels (#1031).
- Lists with many files are read faster (#1067), and a split takes less data to the workers of a
  `DataLoader` (#1174).
- An oracle slot reads only the graph of the component that it replaces (#1137).
- Missing arguments, wrong `runtime` names and devices are found before the run (#1131), and a
  protocol with a text or audio input is refused before the model is loaded (#1216).
- A warning names the `runtime` settings of a graph that have no effect: `taps`, `nodes`, `devices`
  and `deterministic` (#1215).
- The retina boards show the input size of each encoder, from their next build (#1081).
- The names of saved weights do not depend on the installed PyTorch (#1129).
- The error for a file that cannot be read names the dataset, the split and the sample (#1076). The
  error for a damaged copy of a dataset names the folder and the changed file (#1090).
- A fidelity check says how many values are NaN or infinite (#1210).

### Fixed

- A resumed training with a random transform of the dataset gets the same images as one without a
  stop (#1071).
- `tysirai train` takes a graph with modules of the Design tab (#1214).
- Boards and `tysirai compare` compute each metric again as itself, and leave out the samples that
  the prefix of a protocol drops (#1208).
- The LaTeX report shows the pooled score of the folds when the protocol pools them (#1199).
- The leak check, the boards and the recipes read the folds of the new dataset cards (#1203).
- `--check` ends when the drive of the output does not exist, and warns about a model that was chosen
  on a split that is scored (#1200).
- Old checkpoints with a zip archive at their end load, and a cut-off zip file gives a clear error
  (#1202).
- Seven faults of the model and dataset hosts. Among them, a downloaded data file was checked only by
  its size, and an old dataset card was lost when the new one could not be put in place (#1219).
- `tysirai runs score` works on a run made with `--datasets` (#1120).

### Security

- The weights of MiVOLO are checked against their SHA-256 (#1196).
- The HTTP API checks the origin of requests (#1201).

## Older versions

- [0.1.x](docs/changelog/0.1.md): 0.1.0 to 0.1.9
- [0.0.x](docs/changelog/0.0.md): 0.0.1 to 0.0.9
