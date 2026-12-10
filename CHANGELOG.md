# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Training records on the Hub: `scripts/training_cards.py` writes a `training.json` record
  (recipe, code commit, hardware, final loss) to a model trained by TysirAI, after checking that
  the run trained the published weights, and `export_readme` adds a `## Training` section from
  it; `scripts/board_cards.py` keeps the section ([Training](docs/training.md), Section 5).
- The facial age estimation board (#164): boards on several protocols (`protocols`, with `average`
  per protocol, and the aggregate `mean_over_protocols`), error metrics ranked lowest first
  with per-sample absolute errors for the intervals and rank groups (samples without a
  prediction are left out), and `data_variant` to take only runs on the official releases. The
  board (`catalog/boards/age.yaml`), its results `tysirai/Facial-Age-Estimation-Leaderboard-results` and its Space
  `tysirai/Facial-Age-Estimation-Leaderboard` (`boards/spaces/age/`). `tysirai/Qwen3-VL-2B-Age@v1` is
  published.
- Segmentation metrics and the `seg` pack: protocols with `dice`, `iou`, `accuracy`,
  `precision`, `recall`, `specificity`, `pooled_dice`, `pooled_iou` and `hd95`, computed from
  the pixel counts and the HD95 of each image, which the run records instead of the masks
  (`tysirai.eval.metrics.segmentation`); the label reader `seg.isic` for the ISIC lesion
  segmentation releases; the extra `seg` (medpy) ([Protocols](docs/protocols.md), Section 9).
- `scripts/board_cards.py` and `board_results` accept a board on several protocols (the age
  board): the results of every protocol, each citing its own run, error metrics (MAE) in their
  unit instead of percent, and an average named after the board.
- Benchmarks: named, versioned and cited ways of splitting one dataset,
  `benchmarks/<domain>/<name>-<version>.yaml`, with folds and parts that are official splits of
  the card or files of sample ids (`tysirai.catalog.benchmarks`). A protocol entry can name its
  benchmark, a model card names the benchmark and part it was trained on, and the evaluator
  refuses a run whose tested samples are in that part ([Benchmarks](docs/benchmarks.md)).
- The three STR models trained from the recipes, published on the Hub: `tysirai/CRNN-MJST-STR@v1`,
  `tysirai/PBBN-CTC-MJST-STR@v1` and `tysirai/PBBN-BiLSTM-MJST-STR@v1`
  ([Training](docs/training.md), Section 1.2).
- Age results on the official releases of FG-NET, UTKFace, CACD and APPA-REAL (MiVOLO v2, five
  VLMs, the FairFace age groups) next to the `crops-2021` results ([age results](docs/age-results.md));
  `scripts/age_results.py --variant` writes the tables of one dataset variant.
- Results of the three STR recipes (CRNN, PBBN with CTC, PBBN with BiLSTM and CTC) trained
  on MJSynth and SynthText and evaluated on `str/benchmark@v1`
  ([Training](docs/training.md), Section 1.2).
- `scripts/face_demo.py --stream`: the face demo on the stream executor, with the newest frame
  only (LIFO input) and the detection threshold changed live from the keyboard;
  `StreamExecutor` accepts a built executor and `edges` overrides, and `run_indexed` gives
  the input number of each output.
- The face demo ([face demo](docs/face-demo.md), step D6): `face.EDifFIQA@1` (face quality,
  eDifFIQA(T) of the OpenCV Zoo), `face.AdaFace@1` (AdaFace IR-101 of CVLface, ported, from
  `model.safetensors` only), `face.Gallery@1` (identity only with a gallery given at run time),
  `examples/stacks/face_demo.json`, and in `scripts/face_demo.py` a gallery of consenting
  people and an annotated video.
- Video and face tracking (face demo, step D4): `tysirai.data.readers.video.read_video`, the
  frames of a file or a camera in order; `face.ByteTrack@1`, a track id per face kept across
  frames (ByteTrack of `supervision` 0.30.0, new `tracking` extra);
  `examples/stacks/face_age_video.json`; and `scripts/face_demo.py`, one JSON line per face and
  frame.
- `tysirai.runtime.stream.StreamExecutor`, the `stream` mode: executors as threads, `FIFO`,
  `LIFO`, `CONSTANT` and `BROADCAST` links from the `runtime` section, `set_param` between
  steps, and the outputs of the reference executor on lossless links (face demo, step D5).
- `face.EveryFace@1` and `examples/stacks/face_age_all.json`: the age model runs on every face
  of an image (MiVOLO v2 by default) and returns one age per face, with its box, its score and
  the index of its image (face demo, step D3).
- `scripts/age_mivolo_original.py`: runs the original MiVOLO v2 code (timm 0.8.13.dev0) on
  the fidelity set of `age.MiVOLO@1`; the ages agree within 0.000008 years (#116).
- `str.PBBN@1`, the Pyramid Bottleneck Block Network of Bekhouche et al. (Neural Networks
  2022) as a backbone of text crops, with a stride per block and for the pooling of the
  starting block. `src/tysirai/packs/str/graphs/` holds PBBN P4B2 with a CTC head and with a
  BiLSTM and a CTC head, and `src/tysirai/packs/str/recipes/pbbn-{ctc,bilstm}-mjst-v1.yaml`
  train them as the CRNN recipe does (#208).
- Documentation site, built from `docs/` with Zensical (`zensical.toml`, the `docs`
  dependency group) and published at tysirai.com/docs with each release. New pages:
  Installation (the extras, GPU, from source, where the files are kept), Using a published
  model, and Command line, which a unit test keeps in step with the commands. CI builds the
  site in strict mode, so a broken link fails the pull request (#193).
- `docs/adding-a-model.md`: how to port a model (nodes, graph, weights, card, fidelity set,
  zoo test), with `examples/porting/port_tiny_classifier.py`, which a unit test runs (#193).
- Recipes: `data.filter_targets` keeps the samples whose label the CTC decoder can read, and
  `adadelta` takes `rho` and `eps`. `src/tysirai/packs/str/recipes/crnn-mjst-v1.yaml` retrains CRNN on
  MJSynth and SynthText with the settings of the clova training code (#188); its SynthText
  copy needs `tysirai/catalog@v4` or later (published, with the Qwen3-VL-32B-FP8 STR
  graph and its board entry).
- `face.KeepOne@1`: glue from a detector that keeps every face to the nodes that take one face
  per image (the largest valid face). `examples/stacks/face_age.json` stacks a face detector,
  this node, `face.Align5@1` and an age model, with the detector and the age model as slots
  (#189).
- Composition: `tysirai.build` builds a stack of published components. A node of type `graph`
  names a model (a pinned name, a `file://` folder or a slot `${name}`); its public outputs
  are read as `<node>:<output>`, and `slots` in the document or the call choose the
  components. The components are inlined into one flat graph with their weights, so a stack
  runs, saves and loads like any model (a node that fetches its own weights on first use, such
  as `age.MiVOLO@1`, still needs its repository or the cache); ports that do not fit are refused (#189).
- Prefix cache: the prefix graph of a protocol (the face detection and alignment of the age
  protocols) runs once per dataset; its outputs are kept per sample in the local cache folder
  and read by the next models, with the same results. The key covers the prefix graph, the
  outputs and media the protocol uses, the dataset (card, variant, files) and the device type;
  the run record lists it (#190).
- Training: `tysirai train RECIPE --out DIR` and `tysirai.train(recipe, out)` train a graph
  from a recipe (`recipe/1`: model, data, loss on a graph output, optimizer, schedule, steps)
  on one device through `accelerate`. Losses `ctc` (with the alphabet of the model's CTC
  decoder) and `cross_entropy`; checkpoints with `safetensors` weights and a state read with
  `weights_only=True`; a stopped run resumes exactly (`--resume`, `--stop-after`). The `train`
  extra installs `accelerate` (#188).
- MCP tools `evaluate` and `run_status`, offered only with `tysirai mcp --allow-evaluate`: an
  agent starts the evaluation of a pinned model on a protocol in the background, then reads
  its progress, its run id and its metrics (#196).
- Joint transforms (`tysirai.data.transforms`): `HorizontalFlipSwap` flips images, boxes,
  masks and keypoints with `torchvision.transforms.v2` and swaps the left and right keypoints
  of each pair; `FIVE_POINT_PAIRS` for the 5-point face landmarks (#194).
- `docs/stability.md`: what users can rely on from v0.1.0 (the public Python names and
  commands, frozen node types, the zoo test), the deprecation policy and the checks before a
  release. `tests/unit/test_stability.py` fails when a public name, argument, command or option
  is removed (#192).

### Changed

- The STR Space is titled "Scene Text Recognition Leaderboard". Its repository ids
  (`tysirai/STR-Leaderboard` and `-results`) stay, since the published snapshots are cited by them.
- The catalog adds Qwen3-VL-32B-FP8-STR to the STR board (tysirai/catalog#7): 27 models, 19 STR
  models and 8 VLMs. The board snapshot `2026.5` has it, and runs CLIP4STR-B-Synth-STR again
  with 0.0.7.

### Fixed

- The help of `tysirai train` and `tysirai mcp` named the extra they need as `[train]` and
  `[mcp]`, which the terminal formatting dropped ("needs )"); it now says "the train extra" and
  "the mcp extra".
- The age label readers matched file names by exact case, so 15 images of the official FG-NET
  release (`001A02.JPG` where the split file has `001a02.JPG`) got no label. A name now also
  matches without case when only one entry of the split file does (#195).

## [0.0.9] - 2026-12-08

What the comparative STR study needs from TysirAI: ABINet trained on MJSynth and SynthText,
rebuilt from the authors' checkpoint (its license allows non-commercial use only) and ranked on
the STR board; Qwen3-VL-32B in FP8 over several GPUs; a latency benchmark in the setting of the
study; DTR's keep-ratio resize; and evaluation on a subset of the datasets or with node
arguments changed. GOT-OCR 2.0 runs about 5x faster with the same answers. The STR board
snapshot with ABINet-Synth-STR is `2026.4`.

### Added

- `tysirai evaluate --datasets` and `--set NODE.ARG=VALUE` (`datasets=` and `overrides=` of
  `tysirai.evaluate`; `overrides=` of `tysirai.load`): evaluate a subset of the protocol's
  datasets, or a published model with node arguments changed and the same weights. Both are
  part of the run identity, and the run record lists the overrides (#167).
- `keep_ratio` option of `str.ImageProcessor@1`, as DTR's: resize to the input height keeping
  the aspect ratio, then pad on the right by repeating the last column. Off by default, so the
  published graphs do not change. On 300 IIIT5K and CUTE80 crops it gives DTR's output exactly
  with `bilinear` and `bicubic`, and within one grey level with `bilinear_cv2` (#168).
- `vlm.External@1` takes `device_map` (`auto` and the other placements of `transformers`) to
  place a model too large for one GPU over all visible GPUs; the evaluator's move of the graph
  to a device leaves such a model in place. A pre-quantized FP8 repository loads quantized. The
  `vlm` extra now needs `accelerate`, and the `kernels` extra of `transformers` (FP8). Graphs
  without `device_map` keep their hash (#170).
- `tysirai/Qwen3-VL-32B-FP8-STR`: Qwen3-VL-32B-Instruct in FP8 with the settings of the other
  STR VLMs, batches of 2 and `device_map: auto` (#170).
- `tysirai benchmark-latency NAME@VERSION` and `tysirai.eval.latency.benchmark_latency`: time
  per image and peak GPU memory in the setting of the STR study (batch 1, the first 200 IIIT5K
  images after 10 warm-up images, 2 timed passes), as JSON with the device, the torch version
  and the thread count (#171).
- `tysirai models rebuild NAME --original FILE` (`tysirai.api.rebuild_model`): the weights of a
  `rebuild` model are made once into the local cache, and `tysirai.load` then loads the model
  by name, so it can be evaluated and ranked on a board (#180).
- `tysirai/ABINet-Synth-STR@v1`, the ABINet of Fang et al. trained on MJSynth and SynthText,
  as a rebuild model: its license allows non-commercial use only, so the host publishes the
  graph and the weight map, and users rebuild the weights from the authors' checkpoint. The
  original runner `abinet_original` in `scripts/str_original.py` gives its fidelity set; our
  graph matches it on 16 of 16 samples (#173).

### Changed

- CONTRIBUTING.md gives the setup of a GPU machine: `uv sync` installs the CPU wheels of
  torch, as CI needs; `uv pip install --no-sources` then replaces them with the PyPI wheels
  (#172).
- Checkpoint safety: numpy scalars (for example a saved best accuracy) no longer stop the scan
  of a training checkpoint, and `torch.load` reads them with `weights_only=True`. Numpy arrays
  and every other global are still refused (#173).

### Fixed

- `vlm.External@1` no longer passes `stop_strings` to `generate` when the stop string is one
  known token: that token is already the end token, and transformers rebuilt the stop-string
  criteria over the whole vocabulary at every call. GOT-OCR 2.0 runs about 5x faster with the
  same answers (#169).

## [0.0.8] - 2026-12-08

Face detection, the first step of the live demo: four detectors with permissive code and
weights (YuNet, RetinaFace MobileNet-0.25, CenterFace and Ultra-Light RFB-640), the WIDER FACE
card and protocol with AP on the Easy, Medium and Hard subsets, and the Face Detection
Leaderboard, where the intervals and rank groups resample the images. Each detector gives its
published AP to within 0.13 points, except two Hard values (RFB-640 0.82 and CenterFace 0.85
points higher), whose cause is not known. The face board snapshot of this release is `2026.1`.

### Added

- Face pack (`tysirai.packs.face`): the face nodes move there from the age pack.
  `face.YuNetDetector@2` and `face.Align5@2` keep every face of an image, padded to the
  largest number of faces in the batch with a `valid` mask; `examples/all_faces.json` turns
  a folder of images into aligned face crops (#152).
- Detection metrics: `ap` and `ap@<subset>`, the evaluation of WIDER FACE, and the protocol
  `face/wider@v1` on the card `tysirai/WIDER-FACE-Detection@v1` (3,226 validation images; the
  Easy, Medium and Hard subsets come from the evaluation files, read by the face pack). YuNet
  at the setting of opencv_zoo gives its published AP within 0.0001 (#153).
- Three more face detectors with the same output: `face.RetinaFace@1` (MobileNet-0.25),
  `face.CenterFace@1` and `face.UltraLight@1` (RFB-640, no landmarks), run through OpenCV's DNN
  module from pinned, hash-checked ONNX files; the `face` extra now needs OpenCV 5, the first
  version that loads the RetinaFace file (#154, #155).
- Boards rank detection protocols: for AP the images are resampled and AP is computed again
  on each resample, for the intervals and the rank groups.
  The four face detectors on WIDER FACE val, with the published values:
  [docs/face-detection-results.md](docs/face-detection-results.md) (#156).
- The Space of the face detection board, `boards/spaces/face-detection/` (published as
  `tysirai/Face-Detection-Leaderboard`). The code of the board Spaces moves to
  `boards/spaces/common/`; each Space keeps its card, its page and a `config.js` of settings,
  and `scripts/publish_space.py` takes the shared files with `--shared` (#163).

### Changed

- Hub task names: model READMEs get a `pipeline_tag` and dataset READMEs `task_categories`
  only from the Hub's own task names (`str/recognition` is `image-to-text`, `face/detection`
  `object-detection`, `face/age/group` `image-classification`); the real and apparent age,
  which have no Hub task, keep their TysirAI name in the tags only. A README written before
  this change, without `pipeline_tag`, still agrees with its card.
- A board writes a complexity value of 0 (not counted, as for networks run by OpenCV) as
  unknown, so the Space shows an empty cell and no point in the plot (#163).
- The STR fidelity results give the cause of the remaining differences of CRNN-STR,
  DAN-STR and ASTER-STR: on 90 checked samples the current DTR code with the same weights gives
  our prediction on 86, so DTR's prediction file was most likely made with another version of
  its code.

## [0.0.7] - 2026-12-07

Agent frameworks can use TysirAI through an MCP server (`tysirai mcp`): search the catalogs,
read cards, run pinned models on image files and validate graphs; every `run` result carries
the licenses of the model. The STR models and VLMs from the DTR study are checked sample by sample
against DTR's predictions on the lab server. TysirAI is citable through its Zenodo concept DOI.

### Added

- STR fidelity suite (`tests/fidelity/`, step 0.6): the 11 STR models from DTR and the 7 VLMs compared with the predictions of the DTR study, sample by sample; the shares of identical predictions and of same results are floors with their causes (`tests/fidelity/str_dtr.yaml`). It runs on the lab server and is skipped without the runs and DTR's files ([docs/str-results.md](docs/str-results.md), section 3).
- MCP server (`tysirai mcp`, the `mcp` extra; [docs/mcp.md](docs/mcp.md)): the tools `search`, `describe`, `run` and `validate` for agent frameworks, over stdio or streamable HTTP on 127.0.0.1, on the official `mcp` SDK. Model names must be pinned, `trust_code` is always false, files are read only under `--root`, and every `run` result carries the licenses and training data of the model.
- `tysirai mcp --expose NAME@VERSION`: a pinned model as its own tool, with the input and output schemas generated from the ports and semantic tags of its graph.
- The Zenodo concept DOI [10.5281/zenodo.24922611](https://doi.org/10.5281/zenodo.24922611) in `CITATION.cff` (`doi`), and a Citation section in the README with an APA line and a BibTeX entry.

### Fixed

- The "First domains" section of the README gives the current models, test sets, dataset cards and protocols of the STR and age packs.

## [0.0.6] - 2026-12-07

The first age estimation release. The age pack has dataset cards, the age protocols on the
splits of Paplham and Franc with a shared face prefix (YuNet and 5-point alignment), numeric and
age-group metrics, MiVOLO v2, five VLMs zero-shot and a FairFace age-group model, with their
results on the `crops-2021` variant ([docs/age-results.md](docs/age-results.md)). The core
catalog is no longer in the package: it is fetched from the hosts (`tysirai/catalog`).

### Added

- `CITATION.cff`: how to cite the framework (GitHub shows it as "Cite this repository"). Releases are archived on Zenodo, and the concept DOI is added to the file after the first archived release.
- Taxonomy registry (`tysirai.core.taxonomy`): a pack registers its `taxonomy.yaml` (`taxonomy/1`: tasks with their aliases, the families allowed in each role, methods) with `register_taxonomy`; the core merges the files and knows no topic.
- Node declarations: `register_node(spec, roles={"prediction": "ctc"}, method="crnn")`; a node that is a whole model declares several roles.
- Blueprints (`blueprint/1`): `text/str`, `face/age/real`, `face/age/apparent`, `face/age/group` and the generic `vlm` blueprint. The record names the blueprint a model fits or lists why it does not (`misfit`); a card marks a misfit with `blueprint_note`.
- STR taxonomy (`text/str`, alias of `str/recognition`): roles and families after Baek et al., methods checked against their papers; every `str.*` and `vlm.*` node declares its roles. All 25 models of the STR board fit their blueprint.
- Age taxonomy: `face/age/real`, `face/age/apparent`, `face/age/group`.
- Board rows carry the families of each role (`families`); the STR Space filters by prediction family.
- The taxonomy record of a model (task, version of its taxonomy, nodes in each role with their family and method), derived from its graph. A term that the task does not know is an error; a task outside the taxonomy gives a record without a version. Every run records it under `taxonomy`.
- Face nodes of the age prefix: `face.YuNetDetector@1` (YuNet through OpenCV's `FaceDetectorYN`; the model file of opencv_zoo at a pinned commit, checked against its SHA-256; one face per image, `largest` or `center`) and `face.Align5@1` (similarity transform to the 5-point template of OpenCV's `alignCrop`, crop size and margin as arguments). A missing face is an output (`found`), not an error.
- The `face` extra installs `opencv-python-headless`.
- `tysirai.hosts.pinned.fetch_pinned`: one file of a GitHub repository at a pinned commit, checked against its SHA-256 before it enters the cache and when it is read from it.
- Age dataset cards: AgeDB, CACD, FG-NET, UTKFace, APPA-REAL, IMDB-Clean and FACES (`catalog/datasets/*-Age`), with the terms as their official sources state them ([docs/age-dataset-licenses.md](docs/age-dataset-licenses.md)).
- Manifests of variants: a variant can list its files and splits in a TSV next to the card (`manifest`, with its SHA-256), for folders of many files. `scripts/make_manifest.py` writes the manifest of a local copy with the standard library only.
- Age protocols (`age/agedb@v1`, `age/utkface@v1`, `age/cacd@v1`, `age/fg-net@v1`, `age/imdb-clean@v1`, `age/appa-real@v1`): the test folders of the splits of Paplham and Franc (CVPR 2024) or the official test splits, a shared face prefix (YuNet and 5-point alignment to 224 x 224), predictions clipped to [0, 120].
- Numeric metrics (`tysirai.eval.metrics.regression`): MAE, CS@k, the epsilon-error and the MAE by age group. Images without a face and predictions without a number are counted (`no_face`, `failures`) and not scored.
- Label readers for folders of images (`register_labels`, the `labels` field of a variant) and the readers of the age datasets, from the pinned split files of Paplham and Franc and the CSV files of IMDB-Clean; `make_manifest.py --assign` gives the split of each file from a table.
- The age pack registers its taxonomy and blueprints.
- Age VLMs (`configs/age/vlms.yaml`, `scripts/age_vlms.py`): five VLMs of the STR board, zero-shot, with the prompt `age_integer_v1` and the parser `age.IntegerParser@1` (the first integer of the answer; an answer without a number is a failure, counted and not scored). GOT-OCR 2.0 takes no instruction and is left out; Florence-2-large is left out too, since it knows only its task tokens and gives no number for the age.
- MiVOLO v2 as an age node (`age.MiVOLO@1`, `configs/age/MiVOLO-v2-Age`, `scripts/age_models.py`, [docs/age-models.md](docs/age-models.md)): the network ported from WildChlamydia/MiVOLO (Apache-2.0) on the VOLO of timm, with the weights of `iitolstykh/mivolo_v2` (CC BY-NC 4.0) loaded from that repository at a pinned commit and not copied. It gets the face crop of the protocol prefix; the person crop is the zero image.
- Age groups (`face/age/group`): the metrics `class_accuracy` and `one_off` with the class edges `classes` of a protocol; the protocols `age/{agedb,utkface,cacd,fg-net}-groups@v1`, the samples and prefix of their base protocol scored as the 9 FairFace age classes; the node `age.ImageClassifier@1` (an image classifier of the Hub at a pinned commit, weights not copied) and `FairFace-ViT-Groups-Age`, the ViT-B/16 of `dima806/fairface_age_image_detection` (Apache-2.0) ([docs/age-models.md](docs/age-models.md)).
- Age results ([docs/age-results.md](docs/age-results.md)): MiVOLO v2, five VLMs and the FairFace age-group model on the `crops-2021` variant of AgeDB, CACD, FG-NET and UTKFace, with the published values of Paplham and Franc and of MiVOLO; `scripts/age_results.py` writes the tables from the run folders.

### Changed

- A run records the variant of each dataset it read (`identity.data[].variant`), so results on a derived copy such as `crops-2021` are labelled with it; run ids change.
- Model cards are `model-card/3`, with the taxonomy record (`taxonomy`). A `model-card/2` card is read as `/3`, and `check_card` derives its record from the graph. JSON Schema: `docs/schema/model-card-3.json`.
- Dataset cards are `dataset-card/2` (manifests); a `dataset-card/1` card is read as `/2`.
- Protocols are `protocol/2`: a prefix graph run before every model (part of the run identity), numeric metrics with `clip`, `target_std` and `age_groups`, and an entry may read several splits as one set. A `protocol/1` file is read as `/2`.
- The age cards have the splits of the age protocols: the 10 folders of Paplham and Franc for AgeDB and UTKFace (UTKFace now counts the 24,107 in-the-wild images), their train, valid and test folders for CACD.
- A copy derived from a dataset (cropped, resized or renamed) can be a variant of its card when the card states how it was derived. A copy that only its owner holds is declared in a private catalog. The cards of AgeDB, CACD, FG-NET and UTKFace note that the maintainer's results labelled `crops-2021` were made on face crops following Bekhouche et al. (ESWA 2017); the crops and their manifests are not distributed.
- The core catalog is no longer part of the package (TYSIR.md decision 39). Dataset cards, protocols (`catalog/protocols/<pack>/`), boards (`catalog/boards/`) and the graph configurations of the zoo (`catalog/configs/`) live in `catalog/`, published as the item `tysirai/catalog` and fetched through the hosts at the first use, then read from the cache until `tysirai catalog refresh`. The `catalog` setting of `config.yaml` (or `TYSIRAI_CATALOG`) pins a version or names a local folder (`file://`). `tysirai catalog status` shows the setting, the version in use and the latest version. A run records the catalog version in `run.json` (`catalog`; not part of the run id). `tysirai leaderboard build str` names a board of the catalog. A card found in an earlier catalog does not fetch the core catalog. The prefix graph of a protocol is published content too: with `trust_code=False` it may name only registered node types and plain `torch.nn` classes.
- `catalog/` is a git submodule, [tysirai/catalog](https://github.com/tysirai/catalog) at a pinned commit, so the catalog has one source. Clone with `--recurse-submodules` (or run `git submodule update --init`); changes of the catalog are pull requests to that repository.
- A configuration file without `hosts` uses the default hosts (a local store, then Hugging Face); `hosts: []` uses none. Before, such a file had no hosts.

### Fixed

- Runs of `str/benchmark@v1` made with tysirai 0.0.5 were refused by the board build and the release check ("another content of str/benchmark@v1"): the protocol fields added for the age protocols changed the recorded hash of every protocol. The identity of a protocol (`Protocol.identity`) now leaves out these later fields while they hold their default, so a protocol that does not use them keeps its earlier identity.
- The taxonomy record of `tysirai/ASTER-STR` has the sequence stage (`sequence: bilstm`) of the BiLSTM its ResNet runs: a node class can add roles that depend on its arguments (`Node.roles_for`); the other records are unchanged (#133).
- On Windows, a `file://` address with a drive letter (`file:///C:/models/x`) now gives the drive path; the leading slash made the folder not found (#128).
- The FLOP count of a model with grouped-query attention (fewer key and value heads than query heads, as in Qwen3-VL) failed with torch versions that assert equal head numbers, such as 2.9; the key and value heads are now counted as repeated for each query head, as the kernel does (#130).

## [0.0.5] - 2026-12-05

Seven more STR models on the board: MGP-STR (two models), PARSeq, CLIP4STR-B (two models),
MAERec-B and ABINet, converted from their original releases and checked against the original
code on the whole protocol. The STR board has 25 models (18 STR models and 7 VLMs). The board
snapshot of this release is `2026.3`.

### Added

- MGP-STR nodes: `str.MGPSTRModel@1` (the `MgpstrForSceneTextRecognition` of `transformers`, with the LayerNorm epsilon of the original blocks, `block_norm_eps`), `str.MGPSTRCharDecoder@1`, `str.MGPSTRSubwordDecoder@1` (an `external` node: the slow GPT-2 or BERT tokenizer of its repository at a pinned commit) and `str.MGPSTRFusion@1`, with the decoding and fusion of the original test code.
- `tysirai/MGP-STR-Base-STR@v1` (trained on MJSynth and SynthText) and `tysirai/MGP-STR-Base-Union14M-STR@v1` (MJSynth, SynthText, the real data of PARSeq and Union14M-L), Apache-2.0, converted from the original release; they join the STR board. On str/benchmark@v1 their predictions equal those of the original code on 99.96% of the 63,840 samples.
- PARSeq nodes: `str.PARSeqModel@1` (timm's ViT encoder and the two-stream decoder of baudm/parseq v1.0.0, Apache-2.0, with its autoregressive decoding and refinement) and `str.PARSeqTokenizer@1`.
- `tysirai/PARSeq-STR@v1`: PARSeq of the v1.0.0 release (Apache-2.0, trained on the real data of the paper), converted from the original weights; it joins the STR board. On str/benchmark@v1 its predictions equal those of the original code on 99.989% of the 63,840 samples.
- CLIP4STR node: `str.CLIP4STRModel@1` (the CLIP ViT-B/16 encoders of transformers and the visual and cross-modal decoders of VamosC/CLIP4STR 1.0.0, Apache-2.0, with its test-time decoding); an external node that loads the CLIP tokenizer at a pinned commit.
- `tysirai/CLIP4STR-B-STR@v1` (trained on the real data of PARSeq) and `tysirai/CLIP4STR-B-Synth-STR@v1` (MJSynth and SynthText), Apache-2.0, converted from the original release; they join the STR board. On str/benchmark@v1 their predictions equal those of the original code, one image at a time, on all the 63,840 samples; in batches the original code reads some images differently, and the converted models do not depend on the batch.
- `str.ImageProcessor@1`: `normalize` takes one mean and one standard deviation per channel (the CLIP statistics of CLIP4STR).
- MAERec nodes: `str.MAERecModel@1` (timm's ViT encoder and the Transformer decoder of Mountchicken/Union14M, MIT, on MMOCR 1.x, Apache-2.0) and `str.MAERecTokenizer@1` (MMOCR's attention postprocessor).
- `tysirai/MAERec-B-STR@v1`: MAERec-B of the Union14M release (MIT; MAE pre-training on Union14M-U, training on Union14M-L), converted from the original weights; it joins the STR board. On str/benchmark@v1 its predictions equal those of the original code on 99.984% of the 63,840 samples.
- `str.ImageProcessor@1`: `channel_order="bgr"` and `resize_method="bilinear_cv2"` (bilinear without antialiasing, as OpenCV), for the MMOCR pipeline of MAERec.
- ABINet node: `str.ABINetModel@1`, written from the ABINet paper and the names and shapes of the checkpoint, and checked against the original run as a black box (the ABINet code of baudm/parseq is under a non-commercial license and is not ported).
- `tysirai/ABINet-STR@v1`: the ABINet of the PARSeq v1.0.0 release (Apache-2.0, trained on the real data of PARSeq), converted from the original weights; it joins the STR board. On str/benchmark@v1 its predictions equal those of the original code on 99.983% of the 63,840 samples.
- `scripts/str_models.py` converts models that were never in DTR from their original checkpoint (`configs/str/<name>/weight_map.yaml`), and its `reference` stage makes their fidelity sets from the original code (`scripts/str_original.py`, `ORIGINAL_SRC`).
- STR Space: a Datasets tab with the details of each test set from its dataset card (title, group, samples, source, paper, license and terms) and a link to the card; the dataset names of the other tabs link to the same cards. The board build writes these details into `board.json` (`datasets`).

## [0.0.4] - 2026-12-05

VLMs and statistics on the board: the STR board has 18 models (11 STR models, among them ASTER,
and 7 VLMs evaluated zero-shot), each row with a 95% interval and a rank group, and the scores
are written into the model cards on Hugging Face. The board snapshot of this release is `2026.2`.

### Added

- VLM nodes: `vlm.ChatPrompt@1` (images and a fixed instruction to chat conversations), `vlm.External@1` (greedy generation with a `transformers` image-text-to-text model loaded from its own repository at a pinned commit) and `str.WordParser@1` (one word per answer, and whether the answer was clean). The prompt, the model commit, the generation settings and the parsing rules are part of the graph, so they are part of the run identity.
- Extra `vlm` (`transformers`).
- The reference executor runs `external` nodes in-process.
- Complexity reports count the parameters and weights of models that `external` nodes load.
- Leaderboards: a percentile bootstrap interval of the primary value (`ci`) and rank groups for rows whose paired difference is not significant (`rank_group`), computed from the per-sample scores with the seed and settings of the new `statistics` field of `board/1`. Built boards use `board-results/2`. The STR Space shows the group and the interval, and still reads boards of version 1.
- Extra `report` (`scipy`, `rapidfuzz`), needed to build a board.
- Zoo test: every model of the boards is checked against its fidelity set, from its host, in a CI job on every pull request.
- `scripts/release_check.py`: rebuilds a board from the runs and compares it with the published board before a release.
- The dataset cards of the catalog on Hugging Face, one card-only dataset repository each (`tysirai/<name>-STR`, tagged with the card version), with a README generated from the card (`export_dataset_readme`, `scripts/publish_dataset_cards.py`); the `model-index` of the model cards cites them.
- `scripts/board_cards.py`: writes the scores of a board snapshot into the `model-index` of the model cards on Hugging Face, from the built board (`board_results` in `tysirai.hosts.exporters.huggingface`).
- `tysirai/ASTER-STR@v1`: ASTER (the left-to-right decoder of the aster.pytorch reimplementation, MIT), converted from the v1.0 release and checked against DTR; it joins the STR board. LMIM is not published: its recognition decoder was never fine-tuned.
- The seven VLMs of the DTR study on the STR board, published without weights: Florence-2-large, GOT-OCR 2.0 and Qwen3-VL-2B at `@v1`; Qwen3-VL-8B, Qwen2.5-VL-7B, LLaVA-NeXT (Mistral 7B) and InternVL3-8B at `@v2` (smaller batches than their `@v1`, to fit on a 24 GB GPU), with the settings of the study (`configs/str/vlms.yaml`, `scripts/str_vlms.py`).
- `vlm.External@1`: `input_mode` (`chat`, `prompt`, `image_only`), `stop_strings` and `max_batch`. `str.WordParser@1`: mode `trim` (DTR's post-processing).
- Model cards: `model_type` (the facet of the taxonomy: `classical`, `specialized`, `foundation`, `vlm`, `llm`, `generalist`, `hybrid`) and `external` (the repository, commit and license of models that `external` nodes load), checked against the graph, in the new card schema `model-card/2`; a `model-card/1` card is read as `/2` with their defaults. The Hugging Face README of a VLM lists them and is tagged `vlm`.
- Nodes can accept a list of inputs of different shapes (`Node.ragged`); the evaluator then passes a batch of images in dataset order without grouping by size.
- Boards: a `type` per row (from the card); the STR Space shows the type and filters the models by type.

### Fixed

- `scripts/release_check.py` skipped a missing `ci` or `rank_group` on every board; now only a published `board-results/1` board may lack them.
- The Hugging Face README wrote a license that is not a Hub id as `license_name` unchanged; the Hub accepts only lowercase letters, digits, `-` and `.` there, so it is now written in those characters.

## [0.0.3] - 2026-12-04

Datasets, evaluation and the first leaderboard: the 10 STR models are evaluated on 18 test sets,
and the results are published with their predictions and shown on a public board.

### Added

- Dataset cards (`dataset-card/1`) and the STR catalog of 13 datasets, packaged with the wheel: license (redistribution and commercial use stated separately), how to acquire the data from its official source, governance, splits with their sizes, and the SHA-256 of the files of known copies. TysirAI hosts no data.
- `tysirai data scan` and `tysirai data list`: find local copies of cataloged datasets by their checksums, check them, and record them in a local registry; `tysirai.load_dataset` reads a split of a local copy, built on `datasets`.
- Protocols (`protocol/1`): pinned datasets in table order, groups and their averages, label maps, and text normalization. `str/benchmark@v1`: the classic suite, three harder real-world sets and the Union14M-Benchmark, scored with word accuracy and 1 - NED (equal to DTR's metrics).
- `tysirai.evaluate` and `tysirai evaluate NAME --protocol P`: one evaluation loop for all models, writing a run identified by a hash of the model (graph and weights), the protocol, the data, the limit and the framework version. Runs hold every prediction, the scores, the environment and the complexity (parameters and FLOPs); an interrupted run resumes. `tysirai runs list` and `tysirai runs merge` (runs from several machines, checked against their checksums).
- Leaderboards: specification `board/1` and `tysirai leaderboard build SPEC --out DIR`, which checks one run per model (the published files of the model version, the protocol content, no limit) and writes `board.json`, `results.jsonl` and the predictions without labels. The same runs give the same files.
- The STR board (`boards/str.yaml`): the 10 models ranked by the mean word accuracy over 17 test sets. Results and predictions are published in [tysirai/STR-Leaderboard-results](https://huggingface.co/datasets/tysirai/STR-Leaderboard-results) (CC BY 4.0; snapshot `2026.1`) and shown in the Space [tysirai/STR-Leaderboard](https://huggingface.co/spaces/tysirai/STR-Leaderboard), with a ranking per test set and accuracy against cost.
- Extras `data` (`datasets`) and `text` (`rapidfuzz`); evaluating the STR models needs `tysirai[vision,data,text]`.
- Issue template "Request a model".
- Documentation: dataset cards, STR dataset licenses, data access, protocols, evaluation and runs, measured results of the STR models (and the causes of their differences with the DTR study), leaderboards.

### Fixed

- The FLOP count failed on models that feed a parameter to a module (SRN): parameters stop requiring a gradient during the count.

## [0.0.2] - 2026-12-03

Hosts, model cards and the first published models: 10 scene text recognition (STR) models load by name from Hugging Face.

### Added

- Hosts: `Store` and `Publisher` interfaces, logical names (`org/name@v1`, `@latest`), frozen versions, and a `manifest.json` with the SHA-256 of every file of a version.
- Filesystem host and Hugging Face host; on Hugging Face a version is a git tag, and offline mode (`HF_HUB_OFFLINE=1`) uses the versions already in the cache.
- `tysirai.load` and `tysirai.fetch` by name, through the hosts of `~/.tysirai/config.yaml` (by default a local store, then `huggingface.co/tysirai`), or by address (`hf://org/repo@v1`, `file:///path`). A name without a version gives a warning. `model.provenance` records the host, the revision and the SHA-256 of every file.
- Published graphs may use only registered node types and plain `torch.nn` classes, unless `trust_code=True`.
- Model cards (`tysirai_card.yaml`, `model-card/1`): task, interface generated from the graph, lineage, licenses, files, fidelity set, rebuild section and notes. The Hugging Face `README.md` is generated from the card, with a short usage example.
- Safe reading of pickle checkpoints: scan with `picklescan`, then `torch.load(weights_only=True)` (needs PyTorch 2.6 or newer), with a size limit; conversion to `safetensors`.
- Weight maps (`weight-map/1`: drop, rename, transpose, split, concat, cast) and rebuild repositories, which produce the weights of a model locally from its original checkpoints.
- Fidelity sets: published inputs and expected outputs, checked within the tolerances of the card.
- Command line: `tysirai models get` and `tysirai models check`.
- DTR configuration loader: `from_dtr` converts a DTR `PipelineConfig` to a graph and gives the weight map of its checkpoint.
- STR pack: 26 `str.*` node types ported from DTR (processing, tokenizers, transformations, backbones, sequence models and predictions, including ASTER, DAN, MORAN, SRN and LMIM parts), with outputs equal to DTR.
- Extra `vision`: `torchvision`, `pillow` and `timm`, needed by the STR nodes.
- 10 STR models published on [huggingface.co/tysirai](https://huggingface.co/collections/tysirai/tysirai-str-models-6b109b8f57307b60fc08e4b9), each with its card, license notices and a fidelity set of 16 samples: CRNN, VGG-CTC, VGG-BiLSTM-CTC, ResNet-CTC, TPS-ResNet-BiLSTM-CTC, TPS-ResNet-BiLSTM-Attn, TPS-ResNet-BiLSTM-Attn-CS, MORAN, DAN and ResNet-TEncoder-SRN.
- Documentation: model cards, fidelity sets, rebuild repositories, DTR configurations, STR nodes, converting checkpoints.

### Changed

- Text files of a saved model are written with LF line ends, so their checksums are the same on every system.
- Node types in the `torch` namespace cannot be registered.

## [0.0.1] - 2026-12-02

First installable release.

### Added

- Graph format `graph/1`: `pydantic` models, strict validation with one message per problem, JSON and YAML loading (values must be representable in JSON), JSON Schema in `docs/schema/graph-1.json`.
- Schema migrations applied on load, without rewriting files.
- Port types `Tensor`, `Text` and `Chat` with symbolic shapes, dtypes, semantic tags and units of work.
- `Node` base class and a registry of versioned node types (`cls.LinearHead@1`), with plugins through the `tysirai.nodes` entry point group and plain `torch.nn.Module`s by dotted path.
- Graph binding and validation without weights: ports, types, sizes, units (inherited through nodes that declare none), cycles, tagged outputs; deterministic execution order; rendering to Graphviz DOT, Mermaid and images.
- Reference executor for `module` nodes; only the nodes needed for the outputs are built, and optional outputs are computed only when consumed.
- `GraphModel` with local `save_pretrained` and `from_pretrained`: `config.json` (with resolved node versions), `model.safetensors`, and `tysirai.json` with the SHA-256 of both files, checked before loading; pickle files are never read.
- Command line: `tysirai validate` (`--migrate`, `--json`), `describe`, `render`, `--version`; `describe` builds no node and reads no weight.
- Built-in node `cls.LinearHead@1`.
- Documentation: quickstart and graph format reference; examples in `examples/`.
- CI on Linux and Windows with Python 3.11 and 3.13; release to PyPI with trusted publishing.
