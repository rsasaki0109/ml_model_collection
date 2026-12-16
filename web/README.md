# In-browser demo (WebAssembly / WebGPU)

Run the collection's ONNX models on your own phone or PC, in the browser, with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) 1.31.1.
Nothing is uploaded: images and camera frames stay on the device.

- **Online:** `https://<owner>.github.io/ml_model_collection/` once GitHub Pages is
  enabled (Settings → Pages → Source: *GitHub Actions*; the
  [`pages` workflow](../.github/workflows/pages.yml) builds the site).
- **Locally:** serve the repository root over http and open `/web/`:

  ```bash
  python -m http.server 8000            # from the repository root
  # PC:    http://localhost:8000/web/
  ```

  To use your phone's camera, the page has to be a *secure context* (https or
  localhost). Plain `http://<LAN-IP>:8000` works for photos and the sample video,
  but browsers block the camera there, and models are then neither cached nor
  SHA-256-checked. Use the GitHub Pages site, or an https tunnel, on the phone.

Inputs: the sample video (`assets/demo.mp4`), the camera (front / back), or a
photo / video from the device. Tap a model card to download (size shown first)
and run it; adjust the score threshold live, save the annotated frame, **record the
viewer to a video** (⏺: frame and results as drawn, both panels in compare mode; MP4 where
the browser can record it, else WebM), or go full screen. The UI is in English or Japanese
(button at the top). Backends: **WebAssembly** (CPU, SIMD, multi-threaded) everywhere;
**WebGPU** where the browser supports it.

**Speed and responsiveness:** WebAssembly inference runs in ONNX Runtime's own worker
(`env.wasm.proxy`), so the page keeps drawing and reacting while a model runs: on the
test machine (4 CPUs) the page got ~5 animation frames per second during back-to-back
D-FINE-N inference before, ~55 now. The worker costs about 10 % of inference time there
(D-FINE-N ~170 → ~190 ms); `?proxy=0` runs inference on the page's thread instead.
WebAssembly uses ONNX Runtime's plain build (`ort.wasm.min.mjs`: a 15 MB runtime instead of
the WebGPU build's 29 MB, and no asyncify), WebGPU its own build, each loaded on first use.
In compare mode, a pipeline stage with the same model and settings on the same frame runs
once and both panels use its output (↺ on the stage): comparing the two trackers costs one
D-FINE-N per frame, not two. INT8 versions of D-FINE-N and DWPose-s (dynamic and static
quantization, onnxruntime 1.29) were measured and were *not* faster on WebAssembly (within
noise of FP32), so the models stay FP32.

**Compare two models:** press *Compare two models*, then tap a second card: slot A
and slot B run on the same frame and are drawn side by side (or stacked, whichever
fits the screen), each with its own latency, score threshold and result list. The
two slots may be different tasks (e.g. detection vs. pose). The pair is kept in
the URL, so `#model=dfine_n&vs=yolox_s` is a shareable link; for automated checks,
slot B's result is exposed as `window.mlmcLastB` next to `window.mlmcLast`.

**Install / offline (PWA):** the page is installable (Chrome / Edge / Android: the 📲
button or *Install app* in Settings; iPhone / iPad: Share → *Add to Home Screen*) and
works without a network. The service worker (`coi-sw.js`) caches the app shell
network-first (an online visit always gets the current version, with a 4 s fallback to
the cached copy on a slow network) and the ONNX Runtime files cache-first (their CDN
URLs are versioned); models stay in the browser's model cache once run, as before.
Settings → *App & offline* shows what is stored and *Make available offline* stores
the runtime and the page up front. Offline, models that were never downloaded are
greyed out. Without a service worker (plain `http://<LAN-IP>`, `?coi=0`) there is no
offline mode.

**Benchmark this device:** *⏱ Benchmark* (or open `…/web/#bench`) runs the chosen
models on one fixed frame of the sample video (1280×720, t = 1 s), on WebAssembly
and/or WebGPU, and reports for each: ms per frame (pre-processing + inference +
post-processing of the JavaScript runner, i.e. what one live-demo frame costs), FPS,
inference alone, the first run (includes WebGPU shader compilation) and session load
time. Protocol: the runtime is initialised once untimed per backend, then 2 warm-up
runs, then timed runs until 10 are done or 8 s have passed (at least 3); the median is
reported. The default selection is a light set (the smallest model of each task); the
dialog shows how much still has to be downloaded. *Copy as Markdown* gives a table with
a device line (editable name, browser, threads, CPUs, WebGPU adapter); *Save JSON*
keeps every sample. The last result is kept in the browser and exposed as
`window.mlmcBench`. These numbers measure the browser runtime on that device; they are
not comparable to the TensorRT / onnxruntime numbers in `model.yaml`.

## Models

| Task | Models | Where the browser gets the ONNX file |
|---|---|---|
| Image classification | MobileNetV4-Conv-S, MobileNetV4-Conv-M, RepViT-M1.1 | ⬇ Hugging Face (MobileNetV4) · 📦 bundled (RepViT) |
| Object detection | D-FINE-N, D-FINE-S, RT-DETR-R18, YOLOX-S, YOLO26n | 📦 bundled · 📂 YOLO26n (AGPL exporter, not run in CI) |
| Face detection | YuNet-n | ⬇ raw.githubusercontent.com |
| Pose estimation | YOLO26n-pose | 📦 bundled |
| Depth estimation | Depth-Anything-V2-S, MoGe-2-S (metric; tap the image to read metres; **🧊 3D view** of its point map, orbit / pinch to zoom, and **save it as PLY**) | 📦 bundled · ⬇ Hugging Face |
| Background removal | RVM-MobileNetV3 (recurrent: best on video / camera) | 📦 bundled |
| Text (OCR) | PP-OCRv5-mobile-EN, PP-OCRv6-small (multilingual, Japanese included), PP-OCRv6-tiny | ⬇ Hugging Face (detector, recognizer and dictionary) |
| Tap to cut out | EdgeTAM, SAM2.1-Hiera-T (promptable segmentation: tap to include, right-click / − to exclude, save the cut-out as a transparent PNG) | ⬇ Hugging Face (encoder and decoder, weights in `.onnx_data` files) |
| Scene parsing | SegFormer-B0 (ADE20K, 150 classes; tap a region to name it). **Non-commercial** weights (NVIDIA Source Code License): the license text is served with the file and linked from the card | 📦 bundled |
| Upscale ×4 | realesr-general-x4v3, SAFMN-x4, Real-ESRGAN-x4plus (bicubic ⟷ model split view, 1× / 2× / 4× zoom at a tapped point, save the upscaled PNG) | 📦 bundled |
| Whole body | DWPose-s, DWPose-m (133 keypoints: body, feet, face, hands; person boxes from D-FINE-N, loaded with it) | 📦 bundled |

- **⬇ download**: the artifact URL in `model.yaml` is fetched directly when its
  host sends CORS headers (Hugging Face, raw.githubusercontent.com), checked
  against the `sha256` in `model.yaml`, and kept in the browser's Cache Storage
  (downloaded once; “Delete cached models” clears it).
- **📦 bundled**: GitHub release assets have no CORS headers and exported models
  have no upstream URL, so the Pages workflow runs `tools/fetch_model.py` (same
  pinned sources and checks as everywhere else) and serves the file next to the
  page. `web/models/<model>/provenance.json` records the source file's SHA-256.
- **📂 from disk**: always possible: `python tools/fetch_model.py <model>`, then
  “open .onnx from disk” and pick `<task>/<model>/weights/<file>.onnx`.

The list, licenses and URLs come from `model.yaml`:
[`web/catalog.json`](catalog.json) is generated by
[`tools/build_web_catalog.py`](../tools/build_web_catalog.py) and checked in CI.

### float64 graphs

ONNX Runtime Web has no float64 kernels for most operators. The transformers
exports of D-FINE compute their sin-cos position embedding in float64, so the
bundled copy is passed through `patch_for_web` (`tools/mlmc/export.py`), which
moves that branch to float32; the measured artifact itself is unchanged and the
changes are listed in the bundled `provenance.json`. On the sample frame the
patched D-FINE-N gives the same detections as the original to 3 decimals. To
open such a model from disk, make the web copy first:

```bash
python tools/build_web_catalog.py --stage web/models   # needs `pip install onnx`
```

## Pipeline recipes

The **🧪 Pipelines** task chains models of the catalog. A recipe card works like
a model card: it downloads and caches every model in the chain and shows their
total size. Each run lists every stage with its time and the total. The badge
shows the **license of the whole pipeline**: the most restrictive weights
license in the chain, and which model it comes from.

| Recipe | Stages | License of the chain |
|---|---|---|
| Face blur | YuNet-n faces → mosaic over each face (box + 20 %). Works on video and the camera; the snapshot ⤓ saves the anonymized frame | 🟢 BSD-3-Clause |
| People counting | D-FINE-N people (boxes down to score 0.1) → ByteTrack or OC-SORT ([`js/tracker.js`](js/tracker.js), ports of `tools/mlmc/tracking.py` with `tracking/bytetrack`'s and `tracking/ocsort`'s parameters) → line counter: a person counts when their foot point crosses the line, each way, with a 1 % margin against jitter. Tap to move the line; vertical or horizontal. **⇆ Compare trackers** runs both on the same frames side by side, with one shared line | 🟢 Apache-2.0 |
| Workout rep counter | DWPose-s body keypoints (person boxes from D-FINE-N) → rep counter ([`js/reps.js`](js/reps.js)): the largest person is followed; the knee (squats) or elbow (push-ups, curls) angle, smoothed, passes two thresholds with a gap between them (squat: below 115° then above 155° is one rep), so jitter at one threshold does not count. Drawn: the skeleton, the measured angle, the count and a depth gauge; listed: the lowest angle of each rep | 🟢 Apache-2.0 |
| Labelled 3D point cloud | MoGe-2-S metric point map + SegFormer-B0 classes sampled at every point. 3D view in class or photo colours; tap reads class and metres; PLY with a `label` per point (class names as `comment label <id> <name>` lines in the header) | 🔴 NVIDIA non-commercial, from SegFormer-B0 |

Recipes are defined in [`js/recipes.js`](js/recipes.js) (`RECIPES`: stages, runner, settings).
Each stage is a catalog model run by its own runner, so its pre/post-processing is the same one the parity tests check.
The JS trackers are checked against the Python ones in Node ([`tests/web/tracker.spec.mjs`](../tests/web/tracker.spec.mjs)): the same recorded D-FINE-N detections on the demo clip give the same track ids and boxes at every step, for ByteTrack and OC-SORT. BoT-SORT is not in the browser: its camera-motion compensation uses OpenCV sparse optical flow and RANSAC, which a JS port could not reproduce exactly.
The rep counter is checked in Node on synthetic poses whose joint angle follows a known curve ([`tests/web/reps.spec.mjs`](../tests/web/reps.spec.mjs): every rep counted with noise, four frames per rep, no count for shallow bends or jitter, the same person followed while another walks by).

## How faithful is it?

`web/js/runners.js` is a line-by-line port of each model's Python runner (named
in the comment above each class); `web/js/render.js` draws like the Python
`render()` functions. Checked against the Python runners (ONNX Runtime 1.29 CPU)
on one 1280×720 frame of `assets/demo.mp4`, WebAssembly backend in Chromium:

| Model | Python vs browser |
|---|---|
| MobileNetV4-Conv-S, RepViT-M1.1 | same top-5 classes, probabilities within 0.001 (PIL-compatible bicubic resize in JS) |
| YOLOX-S | same 8 detections, box IoU 1.000, score difference < 0.001 (OpenCV-compatible bilinear letterbox in JS) |
| YOLO26n-pose | same 4 persons, box IoU 1.000, score difference < 0.001 |
| D-FINE-N / D-FINE-S / RT-DETR-R18 | same detections, box IoU ≥ 0.995, score difference ≤ 0.005 (served copy has float64 parts cast to float32) |
| YuNet-n | same 2 faces, IoU 1.000 |
| Depth-Anything-V2-S | correlation 0.9999, mean relative difference 0.5 % |
| MoGe-2-S (512 px input) | correlation 0.9997, median relative difference 0.9 % of metric depth |
| RVM-MobileNetV3 | alpha identical (max difference 1e-8) |
| EdgeTAM / SAM2.1-Hiera-T | same masks from the same point prompts (mask IoU ≥ 0.98, predicted IoU within 0.02), against `segment(points=...)` of the Python runner |
| realesr-general-x4v3 / SAFMN-x4 | same upscaled image (PSNR > 90 dB against Python; OpenCV-compatible bicubic downscale and the float `warpAffine` of OpenCV 5 ported to JS) |
| SegFormer-B0 | 99.8 % of pixels in the same class |
| DWPose-s | same 20 persons, keypoints within 0.6 px (mean 0.16 px) |
| PP-OCRv5-mobile-EN / PP-OCRv6-small / PP-OCRv6-tiny | same text lines, polygons identical or within 1 px, identical text for every line read with confidence ≥ 0.9 (DB contours, min-area rectangle, Clipper unclip, OpenCV-compatible cubic `warpPerspective` and CTC decoding ported to JS) |

Resizing follows the Python runners: PIL-compatible bicubic for the timm-style
classifiers, OpenCV-compatible `INTER_LINEAR` (fixed-point weights) for the
letterbox and plain-resize detectors; the canvas's own filters are antialiased and
moved YOLO26n-pose scores by up to 0.07. The depth runners (and YuNet / RVM above
their 1280 px cap) still resize with the canvas.

These checks run in CI for the models a browser can fetch without an export
(YuNet-n, MobileNetV4-Conv-S, YOLOX-S, YOLO26n-pose, RVM-MobileNetV3), together with
end-to-end UI tests: see [`tests/web/`](../tests/web/README.md).
Dynamic-shape graphs are capped for responsiveness (`max_side` in
`tools/build_web_catalog.py`: YuNet and RVM 1280 px, MoGe-2 512 px). Timing in
the page is your device's end-to-end time, not a benchmark record — those come
only from `tools/benchmark.py`.

WebGPU was exercised with Chromium's software adapter (SwiftShader) for YOLOX-S
and D-FINE-N; it has not been measured on real GPUs here.

Not in the demo (yet): BiRefNet-lite (its 1024 px Swin graph took over 10
minutes per image on 4-thread WebAssembly) and BEN2-Base (float16 graph, no
WebAssembly kernels). Other tasks need ports of more involved post-processing
(tracking, captioning, ...).

OCR runs the text detector on the whole image (longest side capped at 1920 px),
then the recognizer on each line, six at a time. On 4-thread WebAssembly a
1280×720 image with six lines took about 0.45 s with PP-OCRv6-tiny, 1.6 s with
PP-OCRv6-small and 1.7 s with PP-OCRv5-mobile-EN. The recognized lines are listed
under the image, with a button that copies them as text.

Tap to cut out encodes the image once (1024×1024; on 4-thread WebAssembly about
0.9 s with EdgeTAM and 5 s with SAM2.1-Hiera-T) and keeps the embeddings; each
tap then re-runs only the prompt decoder (about 0.1 s). A tap on a video pauses
it on that frame; when it plays again, the same points are applied to every new
frame (re-encoded each time, so about one frame per second with EdgeTAM). The
benchmark times the encoder. Graphs whose weights are in a separate
`<file>_data` file are loaded with ONNX Runtime's `externalData` option.

Upscale ×4 follows the Python deployment setting: the image is first shrunk to
320 px on its long side (1280×720 → 320×180, OpenCV bicubic), then upscaled ×4,
so the model's output can be compared with a plain bicubic upscale of the same
input; smaller images are upscaled as they are. On 4-thread WebAssembly:
SAFMN-x4 0.47 s, realesr-general-x4v3 1.2 s, Real-ESRGAN-x4plus 18 s.
SegFormer-B0 takes 0.47 s per 1280×720 frame, DWPose-s 0.49 s and DWPose-m
0.83 s on the benchmark frame (D-FINE-N's person boxes included).

## Adding a model

1. Implement (or reuse) a runner class in `web/js/runners.js` that mirrors the
   Python runner, and register it in `RUNNERS`.
2. Add `"<model>": ("<runner>", {settings})` to `WEB_RUNNERS` in
   `tools/build_web_catalog.py`; add it to `BUNDLE` if its file cannot be
   fetched cross-origin and its fetch needs only torch / transformers / timm.
3. `python tools/build_web_catalog.py`, then compare the page's result
   (`window.mlmcLast` after a run) with the Python runner on the same image.

## Files

```text
web/
├── index.html, style.css
├── coi-sw.js            service worker: COOP/COEP (multi-threaded WASM on static hosting; ?coi=0 disables) + offline cache
├── manifest.webmanifest, icons/   PWA manifest and app icons
├── catalog.json         generated from model.yaml (tools/build_web_catalog.py)
├── data/                ImageNet class names (copied by the generator)
├── licenses/            license texts that travel with redistributed weights (generated)
└── js/
    ├── app.js           UI, inputs, model loading, inference loop, compare mode
    ├── bench.js         on-device benchmark dialog (#bench)
    ├── i18n.js          UI strings (English / Japanese, follows the browser language)
    ├── loader.js        download with progress, SHA-256 check, Cache Storage
    ├── runners.js       JS ports of the Python pre/post-processing
    ├── ocr.js           PP-OCR port: DB boxes (contours, min-area rect, unclip), crops, CTC decoding
    ├── sam.js           SAM 2 / EdgeTAM: encode once, decode each tap's point prompts
    ├── recipes.js       pipeline recipes: chains of catalog models, per-stage times, the license of the chain
    ├── tracker.js       ByteTrack and OC-SORT (ports of tools/mlmc/tracking.py) and the line counter; no DOM, also runs in Node
    ├── reps.js          workout rep counter on body keypoints (joint angle, two thresholds); no DOM, also runs in Node
    ├── record.js        record the viewer canvas to a video file (MediaRecorder)
    ├── view3d.js        3D point-cloud view of MoGe-2's point map (WebGL2, no library) and the PLY export
    ├── render.js        drawing (boxes, faces, skeletons incl. whole body, depth, alpha, text lines, masks and prompts, class maps, super-resolution split view)
    └── imgproc.js       resampling (canvas, PIL- and OpenCV-compatible: linear, cubic, warpAffine), NMS, colour maps
```
