# Prediction explorer

`tysirai runs show` opens the samples of a run in the [FiftyOne](https://github.com/voxel51/fiftyone)
app: each image with its label, the prediction of the model and the per-sample metric values,
so the errors of a model can be sorted, filtered and looked at. It is a local tool: the images
come from your own copy of each dataset, and no sample is downloaded or uploaded. As for an
evaluation, the protocol comes from the catalog in use (fetched once when it is not cached), and
a card whose label reader needs label files (WIDER FACE) reads them from their pinned source.

FiftyOne needs OpenCV 4. The face nodes run on OpenCV 4.14 or 5, so `pip install
"tysirai[face,ui]"` gives one environment with OpenCV 4; the four detectors give the published
WIDER FACE scores on OpenCV 4.14 too (#447). The lock of the repository keeps `face` on OpenCV 5.

```bash
pip install "tysirai[ui]"
tysirai runs list                                     # the run ids
tysirai runs show 32a32f926e4e2cac                    # one run
tysirai runs show 32a32f926e4e2cac --compare 1cc4b7dc17c1b35b   # two runs of one protocol
```

## 1. What is shown

1. The samples of every dataset of the run, found in the local data registry
   (`tysirai data scan`, see [Datasets](data.md)). The command fails when the local copy is not
   the one of the run (another variant or other files), or when a sample of the run is not in it.
2. An image stored as a file is used where it is. An image stored inside a parquet file is
   written once under `<home>/explore/media/` (`TYSIRAI_HOME`, default `~/.tysirai`).
3. The fields of each sample:

| Protocol | `ground_truth`, `prediction` | Per-sample values |
|---|---|---|
| Text recognition (STR) | strings | `correct`, `ned` |
| Medical VQA | strings, and `question` | `exact_match`, `token_recall`, `kind` |
| Numbers (age) | regressions | `abs_error` (clipped as the protocol clips), `found` |
| Age groups | the class of the age; the predicted class | `correct`, `one_off`, `found` |
| Single-label classes | classifications, with the top class and its probability | `correct` |
| Multi-label (chest X-ray) | the positive findings; one score per class | none (AUROC is a set metric) |
| Face detection | boxes, with their scores | none (AP is a set metric) |

4. `dataset` and a tag per dataset of the protocol, so one dataset can be selected in the app.
5. The values are scored again from the predictions, as the protocol scores them. When the
   protocol changed since the run, the command warns: the values follow the current protocol.
6. Not shown yet: verification runs (pairs of samples), segmentation masks, video and audio.

## 2. Comparing two runs

`--compare RUN2` adds the prediction of a second run of the same protocol on the same samples
as `prediction_b`, its values as `<value>_b`, and `agree`: both runs right or both wrong (the
primary per-sample value for VQA), or the same prediction otherwise. Filter `agree` to
`False` to see where two models differ.

1. `agree` is unset where one of the runs has no value (no face found, no prediction).
2. Numbers, multi-label and face detection have no right or wrong per sample, so `agree` is
   unset: compare `abs_error` with `abs_error_b` (age), or the scores of `prediction` and
   `prediction_b`.
3. The two runs must have the same protocol, by name, version and content.

## 3. The FiftyOne dataset

1. The dataset is named after the run, `tysirai-<run id>` (`tysirai-<id>-vs-<id>` with
   `--compare`), and kept in the FiftyOne database: a second `runs show` opens it at once,
   unless the protocol changed since, which builds it again. `--rebuild` builds it again,
   `--delete` deletes it. A build that stops leaves no dataset.
2. FiftyOne sends usage data by default; `runs show` sets `FIFTYONE_DO_NOT_TRACK=true` unless
   you have set it.
3. The dataset info holds the run id, the model, the protocol and its hash, and the catalog
   version of the run.

## 4. Ports and other machines

The app is served by FiftyOne on a local port, 5151 by default (`--port N`). When the run and
the data are on another machine (a GPU server), run the command there with `--remote`: it serves
the app without opening a browser and prints the SSH tunnel to open from your machine:

```bash
# on the server
tysirai runs show 32a32f926e4e2cac --remote
# on your machine, then open http://localhost:5151
ssh -N -L 5151:localhost:5151 USER@HOST
```

The images stay on the server: the app sends each image through the tunnel when a page shows it, and the dataset is not copied to your machine.
