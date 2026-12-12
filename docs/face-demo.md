# The face demo

The face demo runs one graph on a video file or a camera: every face of every frame gets a track, an age, a quality score and, when a gallery of consenting people is given, an identity. It checks in practice that the same graph, with the same weights, is a benchmark model and a deployed system. The weights of the age and recognition models are for non-commercial research only, so the demo is a research demo, shown as recordings, not as a public service.

## 1. The stack

`examples/stacks/face_demo.json` is one graph:

| Node | Type | Output |
|---|---|---|
| `det` | slot `detector` (YuNet by default) | every face of the frame, with 5 landmarks |
| `align`, `every` | `face.Align5@2` (224 x 224, margin 0.4), `face.EveryFace@2` | one batch of face crops, as in the age protocols |
| `age` | slot `age` (MiVOLO v2 by default) | `age:years` per face |
| `align112`, `every112` | `face.Align5@2` (112 x 112), `face.EveryFace@2` | crops on the template of the quality and recognition models |
| `quality` | `face.EDifFIQA@1` | `quality` per face; higher is better |
| `embed`, `gallery` | `face.AdaFace@1`, `face.Gallery@2` | `embedding`, and `identity`, `similarity` and `gallery` when a gallery is set |
| `track` | `face.ByteTrack@2` | `track` per face, kept from frame to frame; it also reads `frames`, the index of each frame in the video |

`face.EveryFace@2` (a `split` node, unit `face`) turns the padded all-faces output of a detector into one batch of faces, with the box, the score and the index of the image of each face (output `image`). The graph checks that these per-face values only feed per-face inputs; `glue.Merge@1` puts them back per image. The smaller stacks `face_age_all.json` (age of every face of an image) and `face_age_video.json` (with the tracker) are steps of the same graph.

## 2. Running it

The script and the stack are in the repository, not in the package: run them from the root of a checkout ([installation from source](installation.md#3-from-source)).

```bash
git clone https://github.com/tysirai/tysirai && cd tysirai
pip install -e ".[face,tracking,vision]"
python scripts/face_demo.py VIDEO --log faces.jsonl --video-out annotated.mp4 --trust-code
```

The script wraps the stack in a [pipeline](pipelines.md) and runs it: the stack between the video source `io.Video@1` and the sinks `face.DemoLog@1` and `face.DemoVideo@1`, with `gallery DIR` run before the start for `--gallery`. For the default stack this is `examples/pipelines/face_demo_full.json`, so the same demo also runs as `tysirai run examples/pipelines/face_demo_full.json --set video.path=VIDEO --set log.path=faces.jsonl --set annotated.path=annotated.mp4 --trust-code`.

1. `VIDEO` is a video file, or the number of a camera (`0`).
2. The log has one JSON line per face and frame: `frame`, `time`, `track`, `box`, `score`, `age`, `quality`, and with a gallery `identity`, `similarity` and `gallery`, the number of the gallery that gave the match (1 for `--gallery`, then one more for each `gallery DIR` command), so a match after a live change can be traced to the gallery that made it. Its first line gives the version of TysirAI, the mode, the frame rate, the number of people in the gallery, `min_quality` and, per component (`det`, `age`), the model of its slot and, for a published one, the host, the revision and the SHA-256 of each of its files as loaded (`models`), so a recording can be traced to the exact weights. The quality and recognition models are pinned in the code of the nodes (a file SHA-256 and a commit, Section 3), so the version of TysirAI names them; they are not listed in `models`.
3. `--video-out` writes the frames with a box and a label (`#track age quality name`) per face.
4. `--min-quality Q` gives no age (null in the log, `?` on the video) to a face whose quality is below Q: a blurred or turned face gives a poor age (TYSIR.md decision 41). Without it, every face gets an age.
5. `--every N` keeps one frame in N. The tracker matches faces between kept frames, so a large N lets faces move too far and their tracks restart.
6. `--slot NAME=MODEL` replaces a slot, for example another detector or a local copy of an age model.
7. `--place NODE=DEVICE` puts a node or a component on its own device, for example `--place age=cuda:1` to run the age model on a second GPU while the rest stays on `--device`; the inputs of a placed node are moved to its device (graph format Section 7.2).
8. `--stream` runs the stack with the stream executor (graph format Section 7.1): each node runs in its own thread, except the nodes that read the frame (the detector and the two alignments), which share one thread so that they work on the same frame; the input keeps only the newest frame (a `LIFO` link of size 1), so the stack always starts on the newest frame and the frames it cannot follow are skipped (the links between nodes still queue up to 8 items). A video file is read at its own frame rate, as a camera would give it. The number of skipped frames is printed at the end, and the log has only the frames that were processed. Only the images of the newest 64 frames are held for the annotated video; a frame that comes out later than that is logged but not drawn. While it runs, type a command and Enter:
   1. `threshold 0.8` changes the detection threshold of the detector; it applies from its next frame;
   2. `pause` drops the frames (the video goes on, as a camera does) until `resume`; the paused frames are counted apart from the skipped ones;
   3. `gallery DIR` sets a new gallery (Section 4) without stopping; the rest of the line is the folder, so it may hold spaces. A folder with no face, or any error while it is read, is reported and ignored, and the old gallery stays.

## 3. Components

1. **Video reader.** `tysirai.data.readers.video.read_video` gives the frames of a file or a camera in order, as `3, H, W` uint8 RGB tensors with their index and time.
2. **Tracking.** `face.ByteTrack@1` and `@2` are ByteTrack (Zhang et al., ECCV 2022) from `supervision` 0.30.0 (MIT), the last release that has it without `opencv-python`; the `tracking` extra installs it. The node is stateful: each call is the next frames of one video, and `reset()` starts a new one. A face that starts no track gets -1. `@2` also reads the index of each frame (graph input type `frame_index`): when frames were skipped since its last call, as in `--stream`, it moves its tracks over each skipped frame before matching, so a face that moved keeps its track; a frame index that does not grow starts a new video. A gap longer than the lost buffer gives the same tracks as running every frame. The demo gives `frames` only to a stack that declares it, so a stack with `face.ByteTrack@1` still runs with `--stack`. On a 45-second clip in `--stream` on one GPU, where about half of the frames are skipped, `@1` gave 79 tracks and `@2` gave 32 (30 once the nodes that read the frame shared one executor); the tracker gives 30 on this clip when it sees every frame.
3. **Quality.** `face.EDifFIQA@1` is eDifFIQA(T) (Babnik et al., IEEE TBIOM 2024) from the OpenCV Zoo (`ediffiqa_tiny_jun2024.onnx`, CC BY 4.0, 7,272,678 bytes), at the commit of YuNet, run by OpenCV on the RGB face scaled to [-1, 1].
4. **Recognition.** `face.AdaFace@1` is the AdaFace IR-101 of CVLface trained on WebFace4M (`minchul/cvlface_adaface_ir101_webface4m` at commit `f2b38d9e`). The IResNet is ported from the CVLface code (MIT) with the same module names; it loads `model.safetensors` (260,980,552 bytes, SHA-256 checked), never the pickle files of the repository. On 8 random inputs it gives the same embeddings as the CVLface network with the same weights (largest difference 0.0, float32 on CPU). The output is the unit-length 512-dimensional embedding.
5. **Gallery.** `face.Gallery@2` gives the closest gallery entry by cosine similarity, or -1 below `threshold` (0.3). It holds no gallery until `set_gallery(names, embeddings)` is called, and the gallery is never saved with the model. A row of zeros (a person of an earlier gallery) never matches, and `gallery` gives the number of the gallery used. `face.Gallery@1`, released in 0.1.0, is unchanged: it has no `gallery` output and does not skip rows of zeros.

## 4. The gallery and privacy

1. `--gallery DIR` holds one folder per person, named after the person, with photos of that person only. The largest face of each photo is embedded, and a person is the mean of their embeddings. The photos are embedded by a small stack of their own, `src/tysirai/packs/face/gallery.json` (the detector the demo uses, with any `--slot` override, the 112 x 112 alignment and AdaFace). It is built without `--trust-code`, and its detector must have the same host, revision and files as the running one, so they never pass through the tracker. The node that gives `align112` its landmarks must be a node of that detector component, with the same type, arguments and weights as in the gallery stack. A photo that cannot be read refuses the gallery, and the gallery in use stays. A detector from a local folder has no recorded host, revision or files, so this check cannot cover it: its files must not change while the demo runs. A gallery is refused when the face path of the stack (`align112`, `every112` and `embed`) is not the same as in this stack: each node must have the same type, arguments and inputs, and every input that comes from the detector must come from the node that gives `align112` its landmarks. Otherwise the embeddings would not be comparable. The outputs `identity`, `similarity` and `gallery` must also come from one `gallery` node of type `face.Gallery@2` that reads `embed:embedding`, the node the demo gives each new gallery. A name keeps its number for the whole run, so a frame matched with an earlier gallery still gets the right name.
2. Only people who agreed in writing go into a gallery (TYSIR.md decision 42). The gallery, the log and the annotated video stay on the machine that runs the demo; they are not committed, published or kept in run directories.
3. Without a gallery, the demo gives no identity.

## 5. Checks

On the lab GPU server, a generated 90-frame clip with two moving faces from UTKFace (one leaves the frame for 10 frames) gave:

1. one track per face for the whole clip, including the face that left and came back;
2. ages within 2.4 years per track (MiVOLO v2);
3. quality between 0.63 and 0.69 for one face and between 0.24 and 0.31 for the other;
4. a cosine similarity of at least 0.80 between embeddings of the same face, and at most 0.10 between the two faces;
5. in `--stream` on one GPU, one track per face on the 18 of 90 frames it processed, and on a 45-second clip of the same scene looped 15 times, 559 of 1,350 frames processed and 30 tracks, one per face and loop.
