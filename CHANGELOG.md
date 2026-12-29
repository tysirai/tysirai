# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.9] - 2026-12-29

A release for generative models and lidar data: a recipe trains a flow matching or DDPM model, a
command draws its samples, a protocol scores them, and dataset cards describe numeric arrays, lidar
scans and their sensors. It also corrects many faults, most of them reported by ldb0071 with scripts
that reproduce them.

### Upgrade notes

- **Augmentation.** `data.augment` draws a new change of each image in every epoch. Before, it drew
  one for the whole training. `redraw: per_run` gives the old behavior, and a run that was started
  before resumes with its own value (#998).
- **Intervals.** The 95% interval of a run draws whole patients, slides or speakers when the dataset
  card names them (#987, #1005), draws shared samples of averaged splits once (#1003), and is exact
  for right or wrong answers (#1008). Most intervals become wider; the scores do not change.
  Published boards get the new intervals at their next edition.
- `pixel_precision` has version 2: an empty mask on an image with a lesion scores 0, not 1. Saved
  runs keep their values (#979).
- `tysirai compare` never gives a bootstrap p-value of 0, and warns when there are too few resamples
  for the number of pairs (#978).
- A video with a rotation tag is turned in evaluation and training, as in pipelines. The id of a run
  does not change, so a run saved before on such clips is given again: evaluate it in a new store.
  The extra `video` needs PyAV 14.1 (#991).
- The FLOPs of models with attention or LSTM layers are higher, since these layers were counted as 0
  before (#994).
- A key given twice in a protocol, a dataset card, a board or a recipe is an error (#997).
- A label that does not fit the loss stops a training before the first step, for every loss (#989).
- `slots` in a `pairs/1` recipe whose model is not a graph file are refused. They were ignored
  before, although `train.json` listed them (#990).
- A handwritten recipe with `adamw` and an `eps` now trains with this value. Before, it was ignored
  without a message (#914).
- `face.Align5` refuses a found face without landmarks. Before, it gave a black crop (#984).
- New core dependency: `regex` (#995).

### Added

- Generative models:
  - `objective` in a recipe trains a `flow_matching` or `ddpm` model, or one of a package (#928).
    The linear schedule of DDPM ends in noise for any number of steps (#977).
  - `tysirai sample` draws samples, one seed each, and can be resumed and shared between machines
    (#940). `--precision` draws in half precision (#982).
  - Protocols with a `generation` section score sets of samples with `frechet` and `mmd` (#963).
  - The extra `generate` installs the packages that these parts need.
- Numeric arrays and lidar scans:
  - A dataset card describes arrays such as depth maps and spectrograms, with their unit and missing
    value, for training and evaluation (#889). An evaluation on another unit or missing value than
    that of the training is refused (#983).
  - Lidar scans are a media type (#962), and a layer can name the `bits` of a stored label (#1001).
  - `lidar.ToRangeImage@1` and `lidar.FromRangeImage@1` convert scans to range images and back, with
    the sensor described in the dataset card (#1011, #1017).
- Datasets:
  - A copy can have a part of the sensors and labels of its card, and says what it is `without`
    (#911).
  - `tysirai/catalog@v13` has cards for KITTI, KITTI-360, nuScenes and Waymo Open Perception. The
    lidar values of KITTI and nuScenes are checked on real scans; those of KITTI-360 are nominal.
- The literature tables are `tysirai/literature@v3`.
- Training:
  - `--workers` reads the images ahead, with the same result (#967).
  - `ema` keeps a moving average of the weights (#969).
  - Label smoothing (#973), Mixup and CutMix (#981), and `betas` and `eps` for Adam and AdamW (#914).
  - `no_decay` takes `model`, the weights that a model names itself, as in timm (#999).
  - `holdout_group: card` holds out whole patients when a probe chooses `C`. A probe that does not
    use it on such a dataset gives a warning (#1002).
- Pipelines: `io.JSONL@2` splits only the inputs that `rows` names (#992).
- Boards: a filter by what the rows were trained on (#966), and a mark for a row that TysirAI trained
  with one seed (#968).
- Text recognition: `str.WordParser@2` keeps an answer that is one word, such as `12:30` (#986).
- Model pages: the usage example loads a real sample (#980, #1004), and a page can show the output of
  a run (#1007).

### Fixed

- `tysirai.load` reads the five published FLAIR models again, which v0.1.8 refused. The patterns of a
  weight map have a time limit instead of a check of their form (#995).
- Windows:
  - A training goes on, and a publish to a local store works, when another program holds a new file
    open for a short time (#996).
  - OpenCV models and gallery photos load from a path with letters such as `ë` (#985).
- A video keeps all its images when their size changes: they are scaled to fit the first size (#993).
- The text and VQA metrics compare predictions and labels in one Unicode form (#988).
- `tysirai runs show` draws the boxes of a turned photo at the right place (#1000).
- The prediction files of a board have no value for an image without a found face (#975).
- An unknown address of the page of `tysirai ui` opens the catalog (#971).

## [0.1.8] - 2026-12-28

A release of research tools: runs can be compared and tested, a trained model can be swept,
checked and resumed safely, and a board says what its rows were made with. It also gives each
dataset one name, and corrects the faults found by the reviews of the framework.

### Upgrade notes

- **Dataset names.** A dataset has one card and one name, whatever the task: `UTKFace-Age` is now
  `UTKFace`, `NIH-ChestXray14-Cls` is `NIH-ChestXray14` (26 cards, the list is `names.yaml` of the
  catalog). An old name still finds its card, a copy scanned under an old name needs no new scan,
  and saved runs stay valid (#893, #895, #899, #900).
- `tysirai.load` returns the model in evaluation mode. Code that trains a loaded model further calls
  `.train()` (#792).
- A row with known test overlap is shown on a board and not ranked (#841), and the rank groups come
  from one test over all pairs of rows (#837). Published snapshots do not change.
- A missing answer is the worst answer for its sample in the quadratic kappa and in AUROC (#849).
  Runs that answered every sample keep their values.
- Images with more than 8 bits per channel, and masks that would be read as empty, are refused
  (#850).
- A recipe whose validation split is scored by a protocol of the catalog is refused, unless it sets
  `data.val_on_test: true` (#896).
- A job of the HTTP API refuses `trust_code: true` (#791).
- A camera or a stream that stops before `limit` ends `tysirai run` with exit code 1 (#852).

### Added

- Comparison and scoring of runs:
  - `tysirai compare` gives paired differences, intervals and tests between runs (#713), and the
    versions and settings that differ between them (#742).
  - `tysirai score` scores a prediction file made outside TysirAI on a protocol (#714).
  - Calibration metrics `ece` and `brier`, and `tysirai runs score` (#711).
  - `tysirai runs list` filters by dataset, model and protocol, and finds the runs whose dataset card
    changed (#743).
  - `tysirai search` lists the protocols of a dataset and the boards that rank on them (#910).
- Training:
  - `tysirai sweep` trains a grid of configurations, and `tysirai train --set` changes a field of a
    recipe (#727). A failure that cannot pass is not tried again (#745).
  - `--check` for `tysirai train` and `tysirai evaluate` finds the problems before a long run (#748).
  - LoRA adapters through `peft` (extra `peft`, #731).
  - Parameter groups, layer decay and weights without decay (#898), and `order: pair`, which draws
    the order of an epoch from the seed and the epoch (#874).
  - A checkpoint of the current step on SIGTERM and SIGHUP (#751), which a sweep passes on to its
    trainings (#753).
  - `tysirai evaluate-checkpoints`, and the evaluation of one checkpoint by its folder (#749).
  - Each attempt keeps its end state and its error (#744).
- Data:
  - `tysirai data make` writes a dataset from its official files, with an optional maker in the card;
    the first one is that of CIFAR-10 (#867, #871).
  - `tysirai data overlap` searches the images of one split in another (#870), and the leak check
    reads the reviewed reports beside a dataset card (#897).
  - `tysirai data scan --verify` hashes every file again (#796).
  - `clusters.tsv` beside a card groups the samples of one slide or image (#840), and
    `evidence.yaml` records the license terms that were read (#747).
- Export: an exported ONNX or TensorFlow Lite file is evaluated on a protocol (#864), and ONNX files
  are written in fp16 and int8 with a measured cost (#875).
- Models:
  - Two classical age models: texture histograms with a linear SVR, `texture.Histograms@1` and
    `reg.LinearSVR@1` (#709, #710, #712), on the age board since snapshot `2026.3` (#715). Their
    cards name the parts of the datasets they were trained on (#912).
  - Three linear probes on the official NIH ChestX-ray14 split (#890), on the chest X-ray board since
    edition `2026.4` (#902).
  - The probes of the five folds of the Figshare brain dataset (#843), and their board and Space tab
    (#846).
  - An image classification guide with a timm ResNet-18 on CIFAR-10 (#730).
  - `str.ImageProcessor@2` gives the pixels in the dtype of the model, for half precision (#799).
- Boards: a row of one model per protocol, for the folds of one dataset (#842), and `made_with`, the
  versions, device and precision of the runs of a row (#830).
- Model cards record the comparison of a port with the original code (#863), which
  `tysirai models check` prints (#872); a weekly CI job makes it for the chest X-ray ports (#861).
- Metric cards have the formula in LaTeX and its symbols (#851), shown in the documentation (#857).
- `tysirai benchmark-latency` times image classification models, with a batch size and the throughput
  (#706).
- The answers of a VLM cut by the token limit are recorded and counted (`vlm.External@2`, #855).
- `publishers` in `config.yaml` limits the organizations that `hf://` addresses load from (#800).
- Records: the code of trainings and the full package list (#707), and the sources of the outside
  packages of a run (#746).

### Changed

- The literature tables are read from a pinned and checked version (#877).
- A pinned model in the cache is loaded without asking the Hub (#859).
- The next training batch is read in a thread while the step runs (#868), and a copy of many files is
  scanned with several threads (#873).
- A dataset is scored from its predictions file, not from a list in memory (#726).
- The cached catalog is checked against its checksums, and a run records its revision (#795).
- The ports of each node are checked during an evaluation (#831).
- `tysirai validate` checks the types of the arguments, names a node that cannot be built, and takes
  `--shape` (#804).
- `main` has a development version between two releases (#823).
- New editions of eight boards with the new rules (#858).
- Docs: the installation on a cluster (#708), the losses of a recipe and the plugin template (#716),
  TF32 and rebuild models on the fidelity page (#702, #704), the selection by MAE in the age guide
  (#703), eight corrections (#813), the gap of the XRV DenseNet-121 to its upstream number (#882), the
  input sizes of the retina encoders with a control run (#892), MedGemma with all six orders of the
  options (#884), and the Figshare probes with five seeds (#906).
- README: the contributors of all repositories (#829).
- CI and tests: the zoo job caches the files of GitHub only (#905), unit tests write nothing into the
  caches of the user (#805), a fixed Brier reference for scikit-learn 1.5 (#741), and no CPU bfloat16
  case on Windows (#834). zensical 0.1.8 (#845).

### Fixed

- Security: the token guard of `tysirai api` could be passed with a crafted `Host` header on Starlette
  before 1.0.1 (#791). Credentials of an address are hidden in error texts (#722). A weight map
  refuses a pattern that could run forever (#797).
- Evaluation:
  - The weights are hashed at each call, so a stored run of older weights is not returned (#793).
  - An interrupted run makes its predictions again when the code changed (#854).
  - Group averages count missing answers in their weights (#725).
  - The leak check sees the splits that chose a model, also for probes and pairs (#798).
  - Predictions with a Unicode line separator are read back (#844).
- Boards accept the runs made before a dataset card had a cluster (#901).
- Training:
  - `--resume` goes back a checkpoint only when the newest one is damaged (#814, #856).
  - Class labels are checked in full by `--check` and at the first step (#802).
  - A sweep reports a complete run of another recipe (#794), refuses a value given twice (#844), and
    reads `1e-05` as a number (#835).
  - `probe/1` gives no weight to a constant feature (#848) and keeps the numbers of v0.1.7 (#903).
- Video: frames have their real time (`io.Video@3`, `io.VideoWriter@2`, `face.DemoVideo@2`, #866).
- Stream and serve: a batch with items of several shapes runs once per shape (#869), and a link joined
  to a batch is sized from the batch (#860).
- MCP: a local model is loaded again when its files change, and the last 8 models are kept (#862).
- SIGTERM and SIGHUP run the cleanup of a command (#729, #750), and the API of `tysirai ui` stops when
  the UI process is killed (#723).
- Files are read as written: a UTF-8 byte order mark (#719, #835), and a key given twice is refused in
  a graph, a recipe and a sweep (#801, #835).
- Clearer errors: typos, missing extras, `--check` without network, out of memory (#801), a count
  below 1 (#718), and the suggested model names (#720).
- `tysirai describe` and `render` take a stack that `validate` accepts (#724), `data list` does not
  count a copy whose folder is gone (#721), and any name prints to a redirected output on Windows
  (#848).
- The API keeps the token file of a server that already runs on the port (#844).
- The GitHub Action installs the CUDA build of PyTorch when the device is not a CPU (#803).

### Catalog

- This release pins `tysirai/catalog@v12` (tysirai/catalog#52 to #64): one name per dataset with
  `names.yaml`, the CIFAR boards, the five-fold brain board, the rows of the classical age models and
  of the chest X-ray probes, the manifests of FG-NET, APPA-REAL and UTKFace, the cluster files of
  PatchCamelyon, VQA-RAD and SLAKE, the maker of CIFAR-10, and the first license evidence.
- The literature tables are `tysirai/literature@v2`, with the new dataset names.

## [0.1.7] - 2026-12-26

A release of the brain MRI topic, of the Design tab of `tysirai ui`, of search from the command
line and of the fixes found by the review of the framework of 2026-12-23.

### Added

- Brain MRI pack (#587, #589, #590, #594, #595, #597, #622, #623, #647, #655, #670, #691;
  [brain MRI](docs/packs/brain/index.md)): the tumor type (meningioma, glioma, pituitary tumor) of
  2D slices.
  - Datasets: the Figshare brain tumor dataset, laid out by patient (label reader
    `brain.figshare`, extra `matlab`), and BDNeuro-MRI without the slices it shares with Figshare
    (reader `brain.bdneuro`, `scripts/brain_bdneuro.py`). 4,742 of the 5,154 tumor images of
    BDNeuro-MRI are Figshare slices, often mirrored, rotated or with another contrast.
  - Models: linear probes of six encoders (DINOv2-ViT-L, ViT-L-IN21k, RAD-DINO, BiomedCLIP,
    RadImageNet ResNet-50, MedSigLIP-448), zero-shot BiomedCLIP and MedSigLIP, and MedGemma 4B
    zero-shot. New nodes: `brain.ResNetEncoder@1`, `brain.HubSigLIPVision@1`.
  - Two boards, `brain-figshare` (fold 1, snapshot `2026.3`) and the external test
    `brain-bdneuro` (snapshot `2026.1`), shown by one Space (#640, #649, #650, #675).
  - The five-fold mean of the probes, from published fold protocols.
- Multiple-choice scoring of a VLM (#647): `vlm.ChoiceScore@1` lists the classes as lettered
  options and gives the probability of each class from the log-probabilities of its letter; no
  text is generated.
- Design tab of `tysirai ui` (#663, #665, #668, #671, #673, #674, #676; TYSIR decisions 81 to
  84): a canvas that writes `graph/1` documents.
  - Combine published models and registered nodes into a stack, checked after each change.
  - Draw a new model and train it.
  - Save a part of a graph as a module with versions (`module://NAME@vN`).
  - Set the size and dtype of each input.
  - New nodes `cls.ImagePreprocess@1`, `cls.TimmBackbone@1` and `cls.TimmClassifier@1` (#668),
    and `cls.HubTimmClassifier@1`, a timm classifier with pinned Hub weights (#690).
  - `tysirai validate` checks a stack by inlining the graphs of its components (#663).
- `tysirai search WORDS` finds models, datasets, protocols and boards in the catalogs, and
  `tysirai literature [TOPIC]` shows the results that papers report (#678).
- `tysirai report SPEC --out DIR` writes the LaTeX tables of a paper from its runs
  (`report/1`, #648); the STR tables give each family its own tables (#651).
- Protocols name the fold of their benchmark (`fold` in a dataset entry, #679), so a protocol can
  test any fold of a cross-validation benchmark. A protocol without the field keeps its hash.
- Protocols are searched in the extra catalogs before the core catalog (#637), and search lists
  them (#644).
- `tysirai train` writes `training.json` beside the model, the training splits that the leak
  check reads for a model without a card (#639, TYSIR decision 80).
- A resumed run records each attempt (`attempts.json`, #620).
- A `rebuild` model whose original files are on Hugging Face at a full commit is rebuilt at the
  first `tysirai.load` or `tysirai evaluate`, with the SHA-256 checks of `tysirai models rebuild`
  (#694); `tysirai models check` uses the same weights (#700).
- Spaces: the address names the board and the edition shown (#614).
- Docs: guide pages for facial age estimation (#612) and scene text recognition (#615).
- CI: a weekly job for the tests that read real pinned files (#611).

### Changed

- The training data of the model is checked before a shard claims the run, and every dataset of
  a protocol before the first one is predicted (#653).
- A board refuses a primary metric without a metric card, which it ranked as higher is better
  (#619).
- MCP: `validate`, `evaluate` and `export` go through the service layer (#616), and `describe`
  marks card texts as data (#602).
- Layering: the framework imports no pack; `Triplets` moved to `tysirai.train.pairs` and is still
  exported by the voice pack (#617).
- STR: one forward pass per batch of images of mixed sizes (#599).
- The chest X-ray board resamples whole patients from snapshot `2026.3` on (#610).
- The `tysirai ui` page and the documentation take the colors, fonts and icons of the shared style
  (#585, #588, #591), and a pre-commit hook checks the colors of the pages (#596).
- Request forms list every board and ask for the task (#654).
- Docs: the age results at snapshot `2026.2` (#613), the unknown VLM test overlap of the age and
  STR boards (#605), the quickstart loads a real model (#608), CONTRIBUTING links the model and
  dataset card steps (#603), the README says how to ask for the removal of hosted weights (#607),
  the pins of the action and the wheel follow the version (#604), the age Space links to the
  literature tables (#598).
- CI: the zoo job has 25 minutes (#664). `types-pyyaml` 6.0.12.20261223 (#667).

### Fixed

- A literature filter without a topic is refused by the service, the MCP tool and the HTTP API
  (`400`); before, the filter was ignored (#681). A topic without the asked dataset gives a hint
  (#593).
- A model of another organization says why it is not found (#645); a path given as a model name
  says how to write a folder, an unknown input type names the closest type, and the help of
  `--stop-after` and of exact resume is clearer (#634).
- The Hub host asks once more before a repository is reported missing, and names the token in the
  miss (#636); `fetch_pinned` asks a busy server again (#606).
- A catalog that cannot be fetched is a plain error, not a traceback (#609).
- A detection or a trial score that is not finite is a failure (#600).
- Multi-GPU training prints the model folder once (#635); `tysirai runs list` shows a model read
  from a folder as `local model` (#638).
- Serve benchmark waits for the warm-up; the sdist includes are anchored at the root (#601).
- Tests: WIDER FACE AP against a plain-loop reference of the original evaluation (#618).
- Windows: `import tysirai` waits for pending GPU work at the exit, so a process on the ROCm
  build of PyTorch ends (#692).

### Catalog

- This release pins `tysirai/catalog@v11` (tysirai/catalog#44 to #51, #693): the brain boards and
  their rows, the BDNeuro-MRI card variant `without-figshare` and `brain/bdneuro@v1`,
  `brain/figshare-fold2@v1` to `fold5@v1`, the ImageNet-1K, CIFAR-10 and CIFAR-100 cards and
  protocols, and the actions of its CI pinned by commit.

## [0.1.6] - 2026-12-24

A release of fixes, of the service layer, of the retina topic and of the second edition of the
age board. It follows the review of the framework of 2026-12-23.

### Added

- Service layer (#497, #499, TYSIR decision 62): `tysirai.service` holds the logic of every
  command; the CLI, the MCP server and the HTTP API call it.
- HTTP API and page (#500, #502, [UI and HTTP API](docs/guides/ui.md)): `tysirai api` serves the service
  functions on FastAPI with a token (extra `api`); `tysirai ui` opens a page that reads the
  catalog, boards, runs, datasets, literature and jobs from it. Long commands run as jobs in
  their own process, with state, log and cancel (`--max-jobs`).
- Metric cards (#498, #501, #506, #509, #511, #523): every metric has a card (`metric/1`) with its
  unit and range; protocols and boards read them; a dataset is scored through the scorer of its
  family; a run records the card version of each metric (`metric_cards`), and a board refuses
  runs scored with different versions of a card (#537). A verification dataset is scored through
  the same table by family (#541).
- Scorers of a pack (#572, closes #485): a metric card can name a scorer of a pack
  (`scorer: package.module:function`), which returns one value per record; the age pack's
  epsilon-error moved there. A run scored before a card version that only adds missing-answer
  rules counts as the new version at full coverage (#569).
- Runs record more (#519, #520, #522): the code of every shard (commit, dirty), the settings of
  each shard, the terms of each dataset read, a leak check per training dataset
  (`checked` or `unknown` with reasons), and the hash of the weights loaded by `tysirai.load`.
- Evaluation progress (#464): progress lines, and batches saved as they are made; a rerun resumes.
- Dataset governance (#519): a withdrawn dataset is refused unless allowed
  (`--allow-withdrawn`), a deprecated one gives a warning; the trainer checks before it writes.
- `val_on_test` in recipes and probes (#520): a validation split that is a test part of a
  benchmark is refused unless set.
- Board statistics (#560): a dataset card can name a cluster (`samples.cluster`: patient, subject,
  slide or image, and a pattern on the sample id); intervals and rank groups then resample whole
  clusters. `board.json` gives the unit of resampling of each dataset and says that no
  multiple-comparison correction is applied; each row gives its coverage (answered and total).
  On NIH ChestX-ray14 a patient bootstrap gives intervals about 1.4 times wider (#473). The
  cards and boards adopt it in a later catalog version and edition.
- Missing answers and multiple comparisons on boards (#568, decision 64): a missing answer is
  scored as its card says (`wrong` for accuracy-type metrics, `lowest` for AUROC, AP, EER and
  TAR@FAR, `excluded` for MAE and epsilon error; these cards are now version 2); a row below 95%
  coverage of a dataset is shown unranked; rank groups use Holm's correction at a family-wise
  level of 5%.
- A run scored before version 2 of a card counts as version 2 on a protocol where it answered every
  sample, when that version changed only the treatment of missing answers (card field
  `same_when_answered`, #569). The published chest X-ray, histopathology, medical VQA and blink
  runs stay valid; a run with a missing answer is refused and named.
- Runs record the version of every installed direct dependency (#552).
- Hashed sample ids (#566): a board specification can set `sample_ids: sha256`, so its published
  predictions carry the SHA-256 of `<card name>/<sample id>`; `python -m tysirai.packs.age.ids`
  gives the ids of a local copy. The age board adopts it in its next edition.
- Age board (#564): the page shows the MAE of each age group per dataset (from the published
  results); a protocol can name card layers (`by_layers`, such as gender and race) whose values
  the run records and scores.
- Training on several GPUs and machines (#574, closes #395 and #426): `tysirai train` under
  `accelerate launch` with FSDP2 shards weights, gradients and optimizer state, writes whole
  checkpoints and resumes exactly (1000 of 1000 steps equal after a kill on 2 GPUs); two
  accelerate nodes give the steps of two processes on one machine. Runs on separate hosts are not
  tested yet.
- Feature cache in training (#570): a recipe can `freeze` its first nodes; their outputs are
  computed once per row and cached on disk (5.4 times faster on a CPU test).
- Per-sample views (#571): the VQA and single-label boards write `samples.json` (the hardest
  samples, errors by type, confusion matrices), shown in a Samples tab of the Spaces; a sample is
  listed only when the shown answers cannot give its label away.
- Retina datasets (#573, catalog #32, closes #399): IDRiD (retinopathy and macular edema
  grades) and RFMiD (release B, 28 labels) with cards, manifests, benchmarks, four protocols,
  label readers, the pack page and its license page. The IDRiD card lists six pairs of
  identical images, one of them across the train and test split.
- Retina probes (#576, closes #400): linear probes of six encoders (RETFound MAE and DINOv2,
  FLAIR, UrFound, DINOv2 and an ImageNet ViT) on the four retina protocols, with results on the
  pack page. `probe/1` can select by `quadratic_kappa` and `auroc`; the feature cache handles
  batches of images of different sizes.
- Retina boards (#577, catalog #34, closes #401): four boards (IDRiD retinopathy and macular
  edema grades, RFMiD 28 labels and disease risk), a static Space, a results page and the probe
  staging script; snapshot `2026.1` on the Hub with 24 probes (links in the docs, #581).
- CITATION.cff names the released version and its date, checked by a test (#578).
- The default catalog is pinned to the version published with the release (`tysirai/catalog@v10`,
  #580, #582), so a newer catalog with fields this release does not read never reaches its users;
  `catalog: tysirai/catalog` follows the latest version. `scripts/catalog_check.py` checks the
  pinned version.
- Tests (#539): a snapshot of the public names that 1.0 freezes, tests for the refusals that had
  none, and a CI job for the extras (audio, ui, mlflow, tflite, monitor).
- Release checks (#535, #536): `scripts/catalog_check.py` compares the published catalog with the
  submodule; the release workflow installs the wheel and requires a green CI run of main on the
  tagged commit; a release checklist in `CONTRIBUTING.md`.
- Tests: an independent oracle for the WIDER FACE AP (#556).
- Docs: every extra on the installation page, and front pages that name every pack (#551);
  environment variables (#505), dependencies and their licenses (#508), a first evaluation
  that runs on a CPU and how to work offline (#540), links from the pack pages to
  tysirai/examples (#510), a README in `examples/` that points to tysirai/examples (#483), three
  fixes from the review of the v0.1.5 website (#467), the topic of the literature tool named by
  its task id in the examples (#575), and the age board page saying that the sample ids of
  snapshot 2026.1 are file names that hold labels (#557).
- Retina: two baselines without retina data, DINOv2 ViT-L/14 and ImageNet ViT-L/16 (#468).

### Changed

- CLI (#558): `-h` is `--help`; an unknown `--device` stops before any work; a misspelled
  node type or protocol gets close names; `doctor` runs without a stack and prints the versions;
  a node argument that the constructor does not take fails validation; `render --out`;
  `evaluate` prints each metric in the unit of its card (`hd95` and `quadratic_kappa` are no
  longer multiplied by 100).
- Models (#567): a misspelled model name gets up to three close names of the namespace (listed
  only on that error); a name that differs only in case uses the cached folder of the model.
- **`GraphModel.from_pretrained` defaults to `trust_code=False`** (#516), as `tysirai.load`,
  `build`, `evaluate` and `train` already did; `validate`, `describe` and `render` (CLI, service,
  HTTP) refuse a graph that names unregistered code unless `--trust-code` is given.
- **Boards** (#520, #522): `test_overlap` is `null` when the overlap cannot be decided (a training
  dataset of another name, or an unknown leak check), `false` only when every training dataset is
  a declared part of the tested version. A board refuses a run whose weights differ from the
  published ones, a run made from a dirty checkout, and rows that read different copies of one
  dataset (for every kind of protocol).
- Protocols are checked before a run starts (#520); the statistics of a board follow the family of
  its protocol (#511).
- Dependency floors (#533): torch 2.6 (pickle checkpoints load from there; below 2.10 they load
  with a warning that names CVE-2026-24747), pillow 13.0, fsspec 2026.6, onnx 1.22, mlflow 3.18,
  datasets 5.0.1, accelerate 1.15, filelock 4.3, typer 0.16, onnxscript 0.7 (`onnx`, `tflite`), safetensors 0.8, torchvision 0.23,
  torchaudio 2.6, scikit-image 0.25. No locked version changes.
- Evaluation (#559): the weights hash is kept on the model until a weight changes, the check of
  a run folder is kept within a process, and the next batch is read while the model runs (256
  JPEG images on a CPU: 1.75 s to 0.96 s).
- CI (#555): a weekly job runs the unit tests on the lowest direct versions.
- Locked versions (#565): torch 2.16, huggingface-hub 2.8, transformers 5.27.1 and 14 others;
  supervision stays at 0.30 (0.34 removed `ByteTrack`). A checkpoint in the format of torch
  before 1.6 loads on torch 2.16 through the restricted unpickler of torch. The Hub host asks for
  the version tags of a repository once per download instead of twice.
- The board build checks every field of a run record that it reads, and names the field of a
  run it skips (#563); the run explorer takes the kind of a metric from its card.
- HD95 is computed with scipy; the `seg` extra no longer installs MedPy (GPL-3.0) (#512).
- Catalog and registry lookups read one card and resolve each copy root once (#534).
- The Hugging Face publisher leaves `.gitattributes` to the Hub (#535).
- CI (#513, #536): zoo cache key, Python 3.12, a coverage floor, a pinned DCO checkout; runs of
  main are no longer cancelled.
- Board Spaces take their colors and base styles from the shared style of tysirai.com (#579);
  without it a page still works, unstyled in part.
- Dependabot watches the Python dependencies of `uv.lock` (#489); soupsieve is updated (#504).

### Fixed

- A board whose two rows share no scored sample on a dataset stops with an error that names the
  rows and the dataset (#560).
- The face extra stays on OpenCV 5 in the lock, with a test: the face crops differ between
  OpenCV 4.14 and 5.1 (#553).
- Training tests the loss before the optimizer step and never saves weights that are not finite
  (#515).
- The executor releases a value after its last reader; `serve` runs the model in eval mode and
  checks the inputs of a request (#514).
- The HTTP API (#532): `/docs` and `/redoc` are gone (they loaded scripts from a CDN), and the
  schema is at `/api/openapi.json`, behind the token; a body without `Content-Length` is refused
  (411); `tysirai ui` opens the host it checked (`127.0.0.1`); the token file is created
  restricted to the user. MCP refuses a network path (`\\host\share`) by its text, before
  resolving it.
- A FLOP count of 0 is not kept in the complexity cache (#533).
- Windows: `job.json` is read again while another process replaces it (#521).
- Small fixes (#538): the dataset license pages say where TysirAI hosts data, public text no longer
  cites the design documents, the Space tabs wrap on phones, the rows of the `tysirai ui` page
  work with the keyboard.

- Age labels and `make_manifest.py --assign` match a release name that differs from the split
  files in case, spaces or a broken JPEG suffix (`24_0_1_20170116220224657 .jpg` and
  `44_1_4_20170116235150272.pg` of UTKFace): all 24,107 images of the UTKFace split files now
  get a split and a label (#554, #562).

### Removed

- `LOWER_IS_BETTER` of the board specification: the direction of a metric comes from its card
  (#501).
- 61 modules that held only a docstring, and the empty extras (#518).

### Catalog

- `tysirai/catalog@v7` on the Hub: the chest X-ray, medical VQA, histopathology and blink
  protocols and boards are now reachable from a PyPI install (v6 stays published, but its manifest
  does not match the `.gitattributes` the Hub wrote, so it fails its check; use v7 or later).
- The CACD card says that the file names hold the age and the name of the person (catalog #31).
- Age board edition 2 (catalog #38, closes #473, #542, #543, #544): subject clusters on the
  FG-NET, CACD and AgeDB cards, so their intervals resample whole people; `age/utkface@v2` and
  `age/appa-real@v2` with the MAE by gender and race (`age/agedb@v2` by gender); the age board on
  the v2 protocols with hashed sample ids. All rows were run again on the official releases,
  which also scores the two UTKFace images of folder 3 left out of snapshot `2026.1`
  (snapshot `2026.2` of the board, docs and Space #582).

## [0.1.5] - 2026-12-22

A finishing release (TYSIR decision 58): no new topic. Chest X-ray and medical VQA are finished,
the documentation is grouped per pack, and the decisions on stability and contributions are public.

### Added

- Medical VQA board and Space (#421, #433, #435, #440, [medical VQA results](docs/packs/medvqa/results.md)):
  the boards `medvqa-vqa-rad` and `medvqa-slake`, snapshot `2026.1`, with the five VLMs zero-shot;
  the Space tysirai/Medical-VQA-Leaderboard shows both boards. The model-index of the five models
  holds the scores of both boards, and the Hub collection "TysirAI medical VQA" holds the Space,
  the results, the models and the cards of VQA-RAD and SLAKE.
- Chest X-ray board snapshot `2026.2` (#407, #408, [chest X-ray results](docs/packs/cxr/results.md)):
  `RAD-DINO-NIH-CXR@v2`, whose v2 cards list NIH ChestX-ray14 among the pretraining data, so its
  row marks the training overlap. The zero-shot VLM table of the chest X-ray page has the
  LLaVA-NeXT-Mistral-7B row, mean AUROC 0.540, run on an NVIDIA A100 (#392, #466).
- Retina pack, encoder nodes (#405): `retina.FLAIRPreprocess@1`, `retina.FLAIRVision@1` and
  `retina.RETFound@1`, and the task `medical/retina/embedding`. The probes follow with the datasets
  (#399, v0.1.6).
- Documentation grouped by section and by pack, with redirects from the old addresses (#417,
  #439, #441): every pack has its page, its results page where it has a board, and its dataset
  licenses page; the licenses pages of the medical and blink packs are written from the cards by
  `scripts/dataset_licenses.py`, checked in CI.
- Stability of the packs and what 1.0 freezes (#413, [stability](docs/reference/stability.md), Sections 5
  and 6); the README states the common format and when a model is reimplemented (#415).
- Contributions under the DCO, checked in CI, and owners per pack in CODEOWNERS (#414).
- A board spread over several machines ([evaluation](docs/guides/evaluation.md), Section 3, #438).
- Prediction explorer (#424, #444, [prediction explorer](docs/guides/explorer.md)): `tysirai runs show
  RUN [--compare RUN2]` opens the samples of a run in the FiftyOne app, with labels, predictions and
  per-sample metric values, from the local copy of each dataset; `--remote` serves it on a GPU server
  for an SSH tunnel. Extra `ui`; with `face`, pip installs OpenCV 4 (#447, #453).
- Sharded evaluation (#431, #443, #446): `tysirai evaluate ... --shard I/N`, one process per GPU;
  the last shard completes the run, the same run as one made in one piece. On several machines,
  `tysirai runs merge` also copies the finished shard files of another store.
- Training curves in MLflow (#427, #448, [training](docs/guides/training.md), Section 3.2):
  `tysirai train --track mlflow` logs the recipe, the loss and learning rate per step and the
  validation scores per epoch, to a tracking server or to a local database; a resume goes on in
  the same MLflow run. Extra `mlflow`; with it, the lock keeps `python-dateutil` below 3.
- Samples tab on the STR board Space (#423, #451): how many of the 30 ranked models read each
  sample, the samples that no model reads with each model's reading, and the errors of each model
  by type, from `samples.json` of the results dataset (`scripts/sample_views.py`); no label and no
  image is shown.
- STR demo in the browser (#423, #456, [export](docs/guides/export.md), Section 7): the Space
  tysirai/STR-Demo reads a word with the ONNX file of `tysirai/CRNN-STR@v1` (tysirai/CRNN-STR-ONNX)
  in ONNX Runtime Web; its code and the notebook that checks it against the Python steps are in
  tysirai/examples, `str/`.
- Mermaid diagrams of graph files in the docs (#423, #449), written by `scripts/graph_diagrams.py`
  and checked in CI: the quickstart, the STR and blink pack pages.
- Single-label metric `quadratic_kappa`, for ordered classes (#399, #442).
- `scripts/board_cards.py` takes several results datasets, for models on more than one board (#435).
- MCP tool `literature` (#465, part of #462, [MCP](docs/guides/mcp.md)): the results that papers report
  for a topic, read from the tables of tysirai/literature and filtered by dataset, metric, year,
  status and text; `TYSIRAI_LITERATURE` names another address or a local build.
- The TysirAI logo in the README, the documentation site and the board Spaces (#457, #458).
- The README links the examples repository tysirai/examples (#454); releasing moves the pins of its
  notebooks to the new version (#455).

### Changed

- The upstream files that `scripts/retina_encoders.py` runs are pinned to a commit and a SHA-256,
  every third-party action is pinned to a commit, and Dependabot updates the pins (#419).
- The workflows and the GitHub Action use checkout 7, setup-uv 10, cache 6, upload-artifact 7 and
  download-artifact 8 (#432). These run on Node.js 24: a self-hosted runner of the TysirAI action
  needs Actions Runner 2.327.1 or later.
- `server.json` keeps the version of `pyproject.toml`, checked by a test (#422).
- AGENTS.md: the roadmap project follows every issue and pull request (#463).
- The face nodes run on OpenCV 4.14 or 5 (#447, #453): RetinaFace through onnxruntime, since
  OpenCV 4 does not load its file, and CenterFace with a new network per input size on OpenCV 4.
  The four detectors give the published WIDER FACE scores on both. The `face` extra adds
  onnxruntime; the lock keeps it on OpenCV 5.

### Fixed

- Two processes fetching the same model version share the finished copy instead of failing on
  the rename (#430).
- Board Spaces drop the replies of a board that is no longer selected, clear it on a switch, and
  stop a request after 30 s (#436).
- In a source checkout, the version recorded by runs, model folders and exports is that of
  `pyproject.toml`, not of an old editable install (#437). Published rows that record an old
  version: the histopathology boards, snapshot `2026.2` (`0.0.5`), and the six rows of chest X-ray
  snapshot `2026.1` and the four retina encoders (`0.1.2`). Their values are right.
- The age pack requires the `vlm` extra, which installs `transformers` for the FairFace age
  classifier: `pip install "tysirai[vision,face,vlm]"` runs the face and age stack (#459, #461).
- The Space card of medical VQA fits the 60 characters of the Hub (#434).
- Documentation: the probe holdout counts images; when a single-label AUROC resample stops a
  build (#398); the gated histopathology encoders are meant for a GPU (#406).

### Release test

All 25 board models (chest X-ray 7, histopathology CRC 9 and PCam 9) were run again in a fresh
run store on a GPU server: every row matches the published rows, the largest difference is
1.39e-04, and no rank changes.

## [0.1.4] - 2026-12-21

### Added

- Histopathology pack `tysirai.packs.histo` (#365, #368, #369, #380, #387,
  [histopathology models](docs/packs/histo/index.md)): the task `medical/classification/multiclass`,
  the label reader `histo.nct_crc`, and the nodes `histo.Preprocess@1` and `@2`, `histo.DINOv2@1`,
  `histo.TimmViT@1` (timm vision transformers, with a fixed set of MLP and activation layers),
  `histo.ResNetClassifier@1` (the TIAToolbox ResNets), `histo.CLIPVision@1` and
  `histo.ZeroShot@1` (QuiltNet-B-32), and `histo.HubTimmViT@1` and `histo.HubDINOv2@1`, which
  load the weights of a gated encoder from its own Hub repository at a pinned commit, so the
  model folder holds no copy of them.
- Histopathology models on the Hub (#368, #380, #382, #387): Midnight-12k with its two linear
  probes, four TIAToolbox ResNets, two QuiltNet-B-32 zero-shot models, and the linear probes of
  five gated encoders (H-optimus-0, Virchow, Prov-GigaPath, Hibou-B, Hibou-L) on NCT-CRC-HE and
  PatchCamelyon. The catalog adds the NCT-CRC-HE and PatchCamelyon cards, the benchmarks
  `histo/nct-crc-official@v1` and `histo/pcam-official@v1`, the protocols `histo/crc@v1` and
  `histo/pcam@v1`, and the boards `histo-crc` and `histo-pcam`, published as snapshot `2026.2`
  with the model-index of every board model on its Hub page (#394).
- Single-label protocols (#365, [protocols](docs/reference/protocols.md), Section 15): a `multiclass`
  section scores one probability per class with `accuracy`, `balanced_accuracy`, `f1_macro` and
  `auroc`, and a bootstrap interval of the primary metric. Scores that are not probabilities are
  refused.
- Single-label boards and the histopathology Space (#381, #386,
  [leaderboards](docs/reference/leaderboards.md), Section 5): a board ranks by `accuracy`,
  `balanced_accuracy` or `auroc`, resampling the samples. The Space
  tysirai/Histopathology-Leaderboard shows both boards.
- Linear probe `probe/1` and the feature cache (#366, #372, #390, [training](docs/guides/training.md),
  Section 7): a frozen model runs once per split and its features are kept in
  `TYSIRAI_CACHE/features`; scikit-learn `LogisticRegression` is fitted for each `C`, chosen on
  the `val` splits or on a holdout of the training rows (`holdout_group` keeps the rows of one
  group, for example one patient, on the same side). `labels: multilabel` fits one binary
  regression per class, chosen by `auroc_mean`, and saves a `cls.MultiLabelHead@1` head. An
  optional `task` names the task of the saved graph.
- Chest X-ray: RAD-DINO and its linear probe on NIH ChestX-ray14 (#391,
  [chest X-ray models](docs/packs/cxr/index.md), Section 8): the node `cxr.DINOv2@1`, the task
  `medical/chest_xray/embedding` and the recipe `rad-dino-nih14-v1`, with the validation images
  drawn by patient. tysirai/RAD-DINO and tysirai/RAD-DINO-NIH-CXR are published (mean AUROC
  0.809 on the official test split). The Qwen2.5-VL-72B yes/no result is in Section 7 (#393).
- Recipe `init` from a pretrained checkpoint (#378, [training](docs/guides/training.md)): a Hub file at
  a pinned revision or an https address, checked by its SHA-256, and a weight map; the other
  nodes are drawn from the seed, and `cover` refuses a map that misses a weight of the named
  nodes.
- Blink: the experiments of the BlinkVideoMAE paper (#374, #375, #377, #379,
  [video nodes](docs/guides/video.md)): every blink graph also gives `cls:probs`;
  `scripts/blink_validation_split.py --draw paper` draws the paper's validation split, whose
  files ship in the pack; one training recipe per graph with the settings of the paper, the
  backbone starting from its Kinetics checkpoint. The catalog adds the HUST-LBEW and
  Epan-EyeBlink2 cards and their F1 and AUC protocols.
- Evaluation decodes video clips (#376).

### Changed

- A recipe reads a relative `ids` file or graph file from its own folder when the file is
  there, else from the current folder as before (#377).
- `probe/1` passes `alpha = 1 / C` to scikit-learn 1.10 and later; the recipe field stays `C`
  (#370).
- A run reused under another model records that model (#383).
- The Midnight PCam probe uses a wider `C` grid (#371).
- Docs: the `<finding>` placeholders of the chest X-ray prompts, and a recipe that splits over
  four GPUs (#364); the chest X-ray board is published (#367).

## [0.1.3] - 2026-12-16

### Added

- Chest X-ray pack `tysirai.packs.cxr` (#331, #334, #335, #336, #339, #337,
  [chest X-ray models](docs/packs/cxr/index.md)): the label reader `cxr.nih14` (the 14 findings of
  NIH ChestX-ray14 in the order of the protocol `cxr/nih14@v1`) and the split of every image
  from the official lists, and the nodes of six models, each checked against its original
  code on a fidelity set: the TorchXRayVision DenseNet-121 (NIH and All) and ResNet-50 at
  512 px, CheXNet with its ten-crop test, BiomedCLIP (zero-shot, prompt pairs) and CheXzero
  (an ensemble of 10 CLIP models, zero-shot). The `cxr` extra installs what they need, and
  `medical/classification/multilabel` maps to the Hub task `image-classification`.
- Chest X-ray models on the Hub (#347, #349, #351, #353, [chest X-ray models](docs/packs/cxr/index.md),
  Sections 3 to 6): the three TorchXRayVision models with their weights at `@v3` (CC BY 4.0,
  stated by TorchXRayVision), BiomedCLIP hosted at `@v2`, and CheXNet and CheXzero as `rebuild`
  repositories whose weights are made from the original files with `tysirai models rebuild`.
  The v2 and v3 cards give a tolerance for `multilabel:logits`. The catalog adds the chest X-ray
  board.
- Multi-label classification (#321, #330, [training](docs/guides/training.md),
  [protocols](docs/reference/protocols.md), Section 12): the semantic tags `multilabel.logits`,
  `multilabel.probs` and `multilabel.labels`; the loss `bce`, with missing labels skipped and
  uncertain labels skipped or counted as 0 or 1 (`loss.uncertain`); validation and epoch
  selection by `auroc_mean`; protocols with a `multilabel` section and the metrics
  `auroc_mean` (with a bootstrap interval) and `auroc_<class>`.
- Multi-label boards and the chest X-ray Space (#332, [leaderboards](docs/reference/leaderboards.md),
  Section 4): a board on AUROC resamples the images; each row gives the training data of its
  card, and a model whose training data includes a test dataset of the board is marked with a
  dagger (`test_overlap`).
- `vlm.YesNoScore@1` (#342, #343, [VLM](docs/guides/vlm.md)): a VLM scores each class of a multi-label
  task by a yes/no question, as `sigmoid(log P(yes) - log P(no))` at the first answer token,
  without generation. `scripts/cxr_vlms.py` writes and stages the chest X-ray VLMs with the
  prompt `cxr_yesno_v1`.
- Rebuild from pickled networks (#339, #347, #349, [rebuild](docs/guides/rebuild.md),
  [converting checkpoints](docs/guides/converting-checkpoints.md), Section 1.1):
  `load_checkpoint(..., module=True)` reads a file that pickles a whole network without running
  any code of its classes, and a rebuild source of a model card takes `module: true`. The
  safety scan reads `.pth.tar` files, and `rebuild` fills a missing `num_batches_tracked`
  (checkpoints of torch before 0.4) and uses less memory.
- Visual question answering (#344, #345, [protocols](docs/reference/protocols.md), Section 14): a `vqa`
  protocol section feeds two model inputs (images and questions) and scores `exact_match` and
  `token_recall`, also over the closed and open questions. Nodes `vlm.QuestionPrompt@1` and, in
  the new pack `medvqa`, `medvqa.AnswerParser@1`. A card variant with `format: records` names a
  reader registered by a pack, for datasets with several samples per image; `medvqa.slake`
  reads SLAKE. The catalog adds the VQA-RAD and SLAKE cards and the protocols
  `medvqa/vqa-rad@v1` and `medvqa/slake@v1`.
- Medical VQA models and boards (#346, #352, [VLM](docs/guides/vlm.md), Section 5,
  [fidelity](docs/reference/fidelity.md)): fidelity sets take text inputs (`inputs.json`);
  `scripts/medvqa_vlms.py` writes and stages the VLMs; boards rank VQA runs with a bootstrap
  interval. The catalog adds the VQA-RAD and SLAKE boards with five VLMs published as v1.
- `tysirai export` (#327, #329, [export](docs/guides/export.md)): writes the network of a published
  model to ONNX, or to TensorFlow Lite with `--to tflite`, with the existing converters, and
  checks it on the fidelity set of the model; a failed check writes nothing. A manual workflow
  (Actions > Export a model) exports a model on a GitHub runner. Extras `onnx` and `tflite`.
- GitHub Action (#323, [GitHub Action](docs/guides/github-action.md)): `uses: tysirai/tysirai@<tag>`
  evaluates a model on a protocol and gives the run id, the results file and a summary table.
- MCP server (#310, #313, #314, #329, #360, [MCP](docs/guides/mcp.md)): `search` filters models by the
  license of their weights; `compose` fills the slots of a stack with pinned models, and `run`
  runs it with the provenance of each component; with `--allow-stream`, stream sessions run a
  pipeline in the background (`stream_start`, `stream_read`, `stream_command`, `stream_stop`);
  with `--allow-export`, the `export` tool. The server is listed in the MCP Registry as
  `io.github.tysirai/tysirai` (`server.json`), published by the release workflow from this
  version on (Section 6).
- Stream executor (#309, #311, #312, [graph format](docs/reference/graph-format.md), Section 7.1): a
  batching executor reads `CONSTANT` keys and joins other streaming keys to the items of its
  batch, and an executor without a streaming input runs on its constants each time one changes.
- Pipelines ([pipelines](docs/guides/pipelines.md)): several sources in one file, read in lockstep
  (#307); the live command `cancel` and `swap KEY VALUE`, through
  `StreamExecutor.swap_constant` (#306); `io.Video@2`, which reads the frame rate of a camera
  (`io.Video@1` gives 30) (#302).
- Trainer ([training](docs/guides/training.md)): several GPUs with DDP under `accelerate launch`, with
  `device_batch_size` for gradient accumulation, and checkpoints with the random states of
  every process (#315, #316, Section 3.1); validation of more than two classes (`accuracy`,
  `f1_macro`) and the losses `l1` and `mse`, validated by `mae` (#300); the torchvision v2
  transforms in `data.augment.transforms`, seeded per row (#304); the SHA-256 of the ids files
  in `ids.json`, checked on resume (#297).
- Energy in `tysirai benchmark-latency` (#338, #340, [evaluation](docs/guides/evaluation.md),
  Section 4): `joules_per_crop` and `mean_power_w`, read through xpustat (`monitor` extra);
  `null` when the device has no counter.
- `video.SampleOrPad@1` takes `size`, so clips of several frame sizes make one batch (#301,
  [video nodes](docs/guides/video.md), Section 1).
- APPA-REAL: the label reader of the age pack reads the real age and the extended annotations
  (`gender`, `race`, `makeup`, `time`, `happiness`) when the copy has their files (#308,
  [dataset cards](docs/reference/dataset-cards.md)).
- Release files carry build provenance attestations, checked with `gh attestation verify`
  (#322, [installation](docs/start/installation.md), Section 5).
- Issue forms: "Request a dataset", and the age and face detection boards in "Request a model"
  (#317, #320).

### Changed

- `tysirai.data.audio.read_wav` decodes with soundfile, so 8 and 24-bit PCM and FLAC are read;
  the `audio` extra names `soundfile` (#299).
- Prefix cache: padded prefixes (all-faces mode) are read from the cache instead of run again
  (#305, [protocols](docs/reference/protocols.md)).
- README: a row of badges and a contributors section (#319, #333).
- Docs: age results on the official AgeDB release (#328, [age results](docs/packs/age/results.md),
  Section 2.1); the STR comparison table renders and the reproduce section covers all 30 models
  (#325, [STR results](docs/packs/str/results.md)); medical VQA results of ten VLMs on VQA-RAD and
  SLAKE (#355, #357, [VLM](docs/guides/vlm.md), Section 5); chest X-ray results of the zero-shot VLMs
  on `cxr/nih14@v1` (#359, [chest X-ray models](docs/packs/cxr/index.md), Section 7).

### Fixed

- Composition keeps the `runtime` section of a stack, with component outputs in `edges` and
  `taps` mapped to their inlined producers (#303, [graph format](docs/reference/graph-format.md),
  Section 9).
- Trainer: `data.filter_targets` counts the frames of the loss per image size when there is no
  `data.resize`; a target that did not fit a narrower image could stop the CTC training (#298).
- Stream executor: closing a run early closes the indexed run at once, instead of at garbage
  collection (#341).
- Hub export: the README metadata `datasets` keeps only Hub dataset ids; the Hub refused a
  README with plain names (#348).

## [0.1.2] - 2026-12-13

### Added

- Trained kinship heads and the `pairs/1` recipe (#271, [training](docs/guides/training.md), Section 6):
  the voice pack heads `voice.ParentAffine@1`, `voice.KinshipTripletNet@1`,
  `voice.KinshipDisentangle@1` and `voice.KinshipHyperbolic@1` train on frozen speaker
  embeddings from a triplets file of the protocol folder (with its SHA-256), with `threads`
  CPU threads (default 8), and `tysirai train --seed` picks the seed. A model with `left` and
  `right` outputs scores its own trials with its head's `score` ([protocols](docs/reference/protocols.md),
  Section 10). Twenty KinshipVoice recipes in `tysirai/packs/voice/recipes`. The KinshipVoice
  card and its two protocols come with the catalog ([protocols](docs/reference/protocols.md), Section
  12), and `scripts/voice_models.py` builds the speaker models, their fidelity sets and cards.
- Video preprocessing nodes (#264, [video nodes](docs/guides/video.md)): `video.SampleOrPad@1`
  (a fixed number of frames per clip, sampled or padded with the last frame) and
  `video.VideoMAEProcessor@1` (the `transformers` VideoMAE processor with the settings of the
  Kinetics checkpoint).
- Binary classification metrics (#266, [protocols](docs/reference/protocols.md), Section 11): a protocol
  with a `binary` section scores predictions of class 0 or 1 with `accuracy`, `precision`,
  `recall`, `f1` (with a bootstrap interval), `specificity` and the counts, per value of a
  layer with `binary.by`, and `f1_macro_by`.
- Blink pack (#269, [video nodes](docs/guides/video.md), Sections 3 to 8): `video.VideoMAE@1`,
  `video.TemporalTokens@1`, `video.VideoMAEClassifierHead@1`, `video.R3D18@1`,
  `cls.MLPHead@1` and `glue.Mean@1`; the pack `tysirai.packs.blink` with its taxonomy,
  blueprint, `blink.TDM@1`, `blink.TemporalEncoder@1` and eight graphs.
- `blink.TDM@2` (#281, [video nodes](docs/guides/video.md), Section 8): the nonlinear temporal
  difference module, and the graph `blinkvideomae-tdm2`.
- Trainer (#278, [training](docs/guides/training.md)): video clips, sample id files for the `train`
  and `val` splits, augmentation of the training rows, `epochs` instead of `steps`, a
  validation after each epoch scored with the binary metrics, selection of the best epoch
  (`select`) and one run per seed (`seeds`). A recipe without these fields trains as before.
- `AGENTS.md` and `CLAUDE.md` (#274): a guide for coding agents.

### Changed

- Feature pull requests no longer edit `CHANGELOG.md`; the release pull request writes the
  section of the version (#274, CONTRIBUTING.md).
- The `audio` extra installs scikit-learn (the null-space projection of the kinship heads),
  and the `video` extra installs what the VideoMAE processor needs.
- Docs: the commit ids cited in the training and age results pages after the history rewrite
  (#280).

## [0.1.1] - 2026-12-13

### Added

- Video media (#261, [data](docs/guides/data.md)): a `video` media of a parquet card is read
  undecoded, and `tysirai.data.video.decode_video` gives every frame of a clip as uint8 RGB
  `(T, 3, H, W)` with PyAV. The `video` extra installs PyAV.
- Serve mode (#241, [graph format](docs/reference/graph-format.md), Section 7.3):
  `tysirai.runtime.serve.Server` runs one graph for many clients. `submit` gives a future per
  request, and a `BATCH` link runs the items of several requests at once, for example the
  faces of all clients before the age model. Limits: `max_pending` requests (`Busy` when
  full), a timeout per request, no `LIFO` or `CONSTANT` link, results copied per request; a
  node error fails only the requests in the stream at that time. `age.MiVOLO@1` is declared
  rowwise. `scripts/serve_benchmark.py` measures a stack with N clients against one client in
  eager.
- `tysirai doctor STACK` (#242, [pipelines](docs/guides/pipelines.md), Section 5): checks the machine
  and a stack before a run (the device, the packages with the extra that gives each, the size
  of the weights, a dry run with the time per node and, with `--fps`, the frame rate the stack
  can follow, the input and the MP4 output), prints a fix for each problem and exits with 1
  when a check fails. It changes nothing on the machine, except downloads into the caches.
- Oracle components (#207, [graph format](docs/reference/graph-format.md), Section 9.1): a stack slot
  filled with `oracle:<public output>=<field>` becomes `eval.Oracle@1`, which gives the fields
  of the evaluation samples (for example the true boxes) with the port types of the default
  component, so the error a component causes can be measured.
- Split and merge nodes (#207, [graph format](docs/reference/graph-format.md), Sections 4 and 5): the
  reference and stream executors run `split` and `merge` nodes, and the graph checks units on
  every binding, so a per-face value cannot feed a per-image input. `face.EveryFace@2` is
  `face.EveryFace@1` as a `split` node (unit `face`); the face stacks use it. A node that
  reads child rows beside per-item inputs names those in `Node.item_inputs` (`valid` for
  `face.ByteTrack@1` and `@2`, and `frames` for `@2`). The generic `glue.Merge@1` puts per-face values
  back in the padded per-image layout. A `LIFO` or `CONSTANT` link cannot carry the rows of a
  split or an input of a merge. `Node.outputs_for(args)` gives output ports that depend on
  the arguments.
- `BATCH` links in the stream executor (#240, [graph format](docs/reference/graph-format.md), Section
  7.1): the executor that reads a `BATCH` key takes up to `max` items, or fewer after
  `timeout_ms`, runs its nodes once on their concatenated values and splits the outputs back
  per item, with their own numbers. Its nodes must declare `Node.rowwise` (row i of each output
  from row i of the inputs only). `StreamExecutor.batched()` gives the batch sizes and the
  waiting time.
- Placement (#239, [graph format](docs/reference/graph-format.md), Section 7.2): `runtime.placement` puts
  a node, or every inlined node of a component, on a device, and `Executor.place` moves each
  placed node's inputs to its device before it runs, in eager and stream mode. `tysirai run`
  applies it and takes `--place NAME=DEVICE`, as `scripts/face_demo.py` does; a model built
  with `tysirai.build` needs an explicit `Executor.place` call.
- Pipelines and `tysirai run` ([pipelines](docs/guides/pipelines.md), #244): one graph file with a source
  node (`io.Video@1`, a file or a camera) and sink nodes (`io.JSONL@1`, `io.VideoWriter@1` with
  boxes and labels, `io.Window@1`), run in eager or `--stream` mode, with `--set NODE.ARG=VALUE`
  and the live commands `pause`, `resume` and `set`. The runner takes the source and the sinks
  out before the graph is built, so graphs and executors are unchanged. Example:
  `examples/pipelines/face_age_video.json`.
- Audio and verification: the voice pack (`tysirai.packs.voice`, `audio` extra) with the graph
  input `audio` and four speaker models (`voice.ECAPA@1`, `voice.ReDimNet@1`,
  `voice.WavLMXVector@1`, `voice.UniSpeechSatXVector@1`); audio media of parquet copies, read
  by `tysirai.data.audio.decode_audio`; verification protocols (`verification`, per-dataset
  `trials` files with their SHA-256) scored by cosine similarity with `eer`, its bootstrap
  interval, `eer_roc` and `tar@far<x>` ([Voice models](docs/packs/voice/index.md),
  [Protocols](docs/reference/protocols.md), Section 10).
- The face demo as a pipeline (#244): `examples/pipelines/face_demo_full.json` with the sinks
  `face.DemoLog@1` and `face.DemoVideo@1` (the rows and labels of the demo), the face pack
  commands `gallery DIR` and `threshold X`, and `tysirai run --do "COMMAND"` (once, before any
  sink opens). Packs register commands with `register_command`; `set` refuses a value of
  another kind and says `queued` in `--stream` mode. The gallery helpers of the demo script
  moved to `tysirai.packs.face.demo`.
- `tysirai.devices`: the default device, synchronization, peak memory, device name, runtime and
  random states for any accelerator type (`cuda`, `npu`, `xpu`, `mps`). Latency, evaluation, run
  provenance, checkpoints and the face demo use it and name no vendor; checked on NVIDIA and AMD
  (ROCm), not yet on Ascend ([installation](docs/start/installation.md), Section 2). Checkpoints store
  `device_rng`; older ones with `cuda_rng` still load.
- `tysirai train` records the git blob id of the graph file it trains (`graph_blob` in
  `train.json`), and `scripts/training_cards.py` refuses a run whose graph is not the file at
  the cited commit ([Training](docs/guides/training.md), Section 5). A resume after the graph file
  changed is refused.
- `scripts/blink_validation_split.py` (#259): a validation split of the HUST-LBEW training
  clips, grouped by shot (both eyes and both spans of a shot on the same side) and stratified
  by class, with a fixed seed. It writes one sample id per line and a `summary.json` with the
  counts and the SHA-256 of each file. The split is not subject-disjoint: the packs have no
  movie identity.
- Face demo ([face demo](docs/packs/face/demo.md)): `--min-quality` gives no age to a face of low
  quality; in `--stream`, the `pause`, `resume` and `gallery DIR` commands; the log header gives
  the host, revision and file SHA-256 of each published component (`GraphModel.component_provenance`,
  kept by `compose`). The gallery photos are
  embedded by the gallery stack of the face pack (`src/tysirai/packs/face/gallery.json`). The labels of the annotated video are larger
  (scaled to the frame), on a filled background, and stay inside the frame (a label wider than the frame is cut at its right edge). `face.Gallery@2` (used by the demo stack): as
  `face.Gallery@1`, plus `gallery`, the number of the gallery that gave each match, which the log
  records, and a removed person (a row of zeros) never matches. `face.Gallery@1` is unchanged
  in its outputs and now replaces its names and embeddings in one assignment.
- `face.ByteTrack@2`: ByteTrack that also reads the index of each frame (input type
  `frame_index`) and moves its tracks over the frames skipped since its last call; the face demo
  uses it, so `--stream` keeps the track of a face across skipped frames.

### Changed

- `scripts/face_demo.py` wraps its stack in a pipeline and runs it with
  `tysirai.runtime.pipeline.run` (#244); its options and log rows are unchanged. The log header
  now gives the mode, the frame rate and the models, no longer the stack name and slots (the
  slot models are in `models`). In `--stream` mode the images of the newest 64 frames (was 32)
  are held for the annotated video.

### Fixed

- Stream executor: a `LIFO` key read by more than one executor is refused. Each reader dropped
  other items, so a node that joins their paths matched few items and could wait forever. The
  face demo runs the detector and both alignments, which read the frame, in one executor:
  `--stream` skipped most frames and could deadlock when the detector was slower than the video.

## [0.1.0] - 2026-12-11

### Added

- Training records on the Hub: `scripts/training_cards.py` writes a `training.json` record
  (recipe, code commit, hardware, final loss) to a model trained by TysirAI, after checking that
  the run trained the published weights, and `export_readme` adds a `## Training` section from
  it; `scripts/board_cards.py` keeps the section ([Training](docs/guides/training.md), Section 5).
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
  segmentation releases; the extra `seg` (medpy) ([Protocols](docs/reference/protocols.md), Section 9).
- `scripts/board_cards.py` and `board_results` accept a board on several protocols (the age
  board): the results of every protocol, each citing its own run, error metrics (MAE) in their
  unit instead of percent, and an average named after the board.
- Benchmarks: named, versioned and cited ways of splitting one dataset,
  `benchmarks/<domain>/<name>-<version>.yaml`, with folds and parts that are official splits of
  the card or files of sample ids (`tysirai.catalog.benchmarks`). A protocol entry can name its
  benchmark, a model card names the benchmark and part it was trained on, and the evaluator
  refuses a run whose tested samples are in that part ([Benchmarks](docs/reference/benchmarks.md)).
- The three STR models trained from the recipes, published on the Hub: `tysirai/CRNN-MJST-STR@v1`,
  `tysirai/PBBN-CTC-MJST-STR@v1` and `tysirai/PBBN-BiLSTM-MJST-STR@v1`
  ([Training](docs/guides/training.md), Section 1.2).
- Age results on the official releases of FG-NET, UTKFace, CACD and APPA-REAL (MiVOLO v2, five
  VLMs, the FairFace age groups) next to the `crops-2021` results ([age results](docs/packs/age/results.md));
  `scripts/age_results.py --variant` writes the tables of one dataset variant.
- Results of the three STR recipes (CRNN, PBBN with CTC, PBBN with BiLSTM and CTC) trained
  on MJSynth and SynthText and evaluated on `str/benchmark@v1`
  ([Training](docs/guides/training.md), Section 1.2).
- `scripts/face_demo.py --stream`: the face demo on the stream executor, with the newest frame
  only (LIFO input) and the detection threshold changed live from the keyboard;
  `StreamExecutor` accepts a built executor and `edges` overrides, and `run_indexed` gives
  the input number of each output.
- The face demo ([face demo](docs/packs/face/demo.md), step D6): `face.EDifFIQA@1` (face quality,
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
- `docs/guides/adding-a-model.md`: how to port a model (nodes, graph, weights, card, fidelity set,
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
- `docs/reference/stability.md`: what users can rely on from v0.1.0 (the public Python names and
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

## Older versions

- [0.0.x](docs/changelog/0.0.md): 0.0.1 to 0.0.9
