# ml_model_collection

<!-- BEGIN:pitch -->
**61 vision models across 16 tasks: every license checked, every number measured here, every model a plain ONNX file. 24 of them run in your browser.**
<!-- END:pitch -->

<h3 align="center"><a href="https://rsasaki0109.github.io/ml_model_collection/web/">▶ Try it in your browser</a></h3>
<p align="center">On your own phone or PC: sample clip, camera or your photos. Nothing is uploaded; once a model has run, it works offline.</p>

<table>
<tr>
<td width="50%"><a href="https://rsasaki0109.github.io/ml_model_collection/web/#model=ppocrv6_small"><img src="assets/web_ocr.jpg" alt="OCR in the browser: PP-OCRv6-small reads English and Japanese lines, slanted text included"></a><br><b>Read text</b> — PP-OCRv6, Japanese included</td>
<td width="50%"><a href="https://rsasaki0109.github.io/ml_model_collection/web/#model=edgetam"><img src="assets/web_sam.jpg" alt="Tap to cut out: EdgeTAM segments the van from two taps"></a><br><b>Tap to cut out</b> — EdgeTAM / SAM 2.1, two taps on the van</td>
</tr>
<tr>
<td width="50%"><a href="https://rsasaki0109.github.io/ml_model_collection/web/#model=safmn_x4"><img src="assets/web_sr.jpg" alt="Upscale x4: bicubic on the left, SAFMN-x4 on the right, zoomed 2x"></a><br><b>Upscale ×4</b> — bicubic ⟷ SAFMN-x4, split view and zoom</td>
<td width="50%"><a href="https://rsasaki0109.github.io/ml_model_collection/web/#model=dwpose_s"><img src="assets/web_wholebody.jpg" alt="Whole-body pose: DWPose-s, 133 keypoints per person"></a><br><b>Whole body</b> — DWPose-s, 133 keypoints per person</td>
</tr>
</table>

<!-- BEGIN:toc -->
[Why this collection](#why-this-collection) · [Tasks](#tasks) · [Quick start](#quick-start) · [Models by task](#models-by-task) · [The browser demo](#the-browser-demo) · [Find a model](#find-a-model) · [Command-line tools](#command-line-tools) · [Principles](#principles) · [Layout](#layout) · [Contributing](#contributing) · [License](#license)
<!-- END:toc -->

## Why this collection

- **🟢🟡🔴 License-checked, per component.** Code and weights licenses are recorded separately, each with an evidence link; when upstream says nothing we write `unknown`, never "probably fine". The traps are flagged where you pick the model: Depth-Anything-V2-**S** weights are Apache-2.0 but **B** is non-commercial; SegFormer's code *and* weights are NVIDIA non-commercial; every released place-recognition model is trained on non-commercial data; YOLO11/YOLO26 are AGPL-3.0.
- **📏 Measured here, with the conditions next to the number.** Accuracy is measured on the exported ONNX file, not copied from the paper; latency and peak VRAM come only from [`tools/benchmark.py`](tools/benchmark.py), recorded with GPU, runtime, precision, batch, input shape and the file's SHA-256. Paper numbers are shown too, labelled "reported".
- **📦 One ONNX file, everywhere.** Each model is a plain ONNX file plus a short pre/post-processing runner, pinned to an upstream commit and reproducible from source. The same file runs with ONNX Runtime on CPU, CUDA and TensorRT, and in the browser (WebAssembly / WebGPU), where the JavaScript port is checked against the Python runner in CI.

## Tasks

<!-- BEGIN:task_index -->
| Task | Models | In browser | Weights licenses | Best measured accuracy | Fastest on T4 TensorRT FP16<br>(model-only latency) |
|---|---|---|---|---|---|
| [Object detection](object_detection/README.md) | 14 | [▶ 5](https://rsasaki0109.github.io/ml_model_collection/web/#model=dfine_n) | 🟢11 🟡2 ⚪1 | COCO AP **53.5** — RT-DETRv4-M | RF-DETR-N — 3.7 ms |
| [Segmentation](segmentation/README.md) | 5 | [▶ 3](https://rsasaki0109.github.io/ml_model_collection/web/#model=edgetam) | 🟢4 🔴1 | COCO mask AP **40.1** — RF-DETR-Seg-N | RF-DETR-Seg-N — 5.1 ms |
| [Depth estimation](depth_estimation/README.md) | 4 | [▶ 2](https://rsasaki0109.github.io/ml_model_collection/web/#model=depth_anything_v2_small) | 🟢3 🔴1 | NYUv2 AbsRel **0.06** — Depth-Anything-V2-B | Depth-Anything-3-S — 5.2 ms |
| [Pose estimation](pose_estimation/README.md) | 3 | [▶ 1](https://rsasaki0109.github.io/ml_model_collection/web/#model=yolo26n_pose) | 🟢2 🟡1 | COCO keypoint AP **68.0** — RTMPose-s | YOLO26n-pose — 4.5 ms |
| [Optical flow](optical_flow/README.md) | 3 | – | 🟢3 | Sintel final EPE **2.777** — NeuFlow-v2 | NeuFlow-v2 — 16.5 ms |
| [Super-resolution (x4)](super_resolution/README.md) | 3 | [▶ 3](https://rsasaki0109.github.io/ml_model_collection/web/#model=safmn_x4) | 🟢3 | Urban100 PSNR-Y **25.98** — SAFMN-x4 | realesr-general-x4v3 — 12.9 ms |
| [Background removal / matting](background_removal/README.md) | 3 | [▶ 1](https://rsasaki0109.github.io/ml_model_collection/web/#model=rvm_mobilenetv3) | 🟢2 🟡1 | DIS-VD S-measure **0.895** — BEN2-Base | BiRefNet-lite — 93.2 ms |
| [Face detection](face_detection/README.md) | 3 | [▶ 1](https://rsasaki0109.github.io/ml_model_collection/web/#model=yunet_n) | 🟢2 🔴1 | WIDER FACE hard AP **83.73** — RetinaFace-MV2 | YuNet-n — 4.5 ms |
| [OCR (scene text)](ocr/README.md) | 3 | [▶ 3](https://rsasaki0109.github.io/ml_model_collection/web/#model=ppocrv6_small) | 🟢3 | ICDAR2015 end-to-end H-mean **30.5** — PP-OCRv6-small | PP-OCRv5-mobile-EN — 5.0 ms |
| [Feature matching](feature_matching/README.md) | 3 | – | 🟢2 🔴1 | HPatches H-AUC@3px **70.1** — RaCo-ALIKED+LightGlue | SuperPoint+LightGlue — 30.8 ms |
| [Multi-object tracking](tracking/README.md) | 3 | – | 🟢3 | MOT17-train HOTA **40.6** — ByteTrack | ByteTrack — 6.1 ms |
| [Image classification](image_classification/README.md) | 4 | [▶ 3](https://rsasaki0109.github.io/ml_model_collection/web/#model=mobilenetv4_conv_medium) | 🟢4 | ImageNetV2 top-1 **70.51** — SigLIP2-B/16 (zero-shot) | MobileNetV4-Conv-S — 1.0 ms |
| [Point tracking](point_tracking/README.md) | 2 | – | 🟢2 | TAP-Vid DAVIS AJ **59.3** — BootsTAPIR-online | BootsTAPIR-online-fast — 51.8 ms |
| [Image captioning](image_captioning/README.md) | 2 | – | 🟢2 | COCO CIDEr **123.6** — Florence-2-base | Florence-2-base — 40.5 ms |
| [Whole-body pose](wholebody_pose/README.md) | 3 | [▶ 2](https://rsasaki0109.github.io/ml_model_collection/web/#model=dwpose_s) | 🟢3 | COCO-WholeBody whole AP **68.8** — RTMW-l-384 | DWPose-s — 7.7 ms |
| [Visual place recognition](place_recognition/README.md) | 3 | – | 🟢3 | SPED R@1 **90.3** — MegaLoc | EigenPlaces-R50 — 3.7 ms |
<!-- END:task_index -->

<sub>🟢 permissive · 🟡 copyleft · 🔴 non-commercial / restricted · ⚪ unknown (weights license). Each task section under [Models by task](#models-by-task) shows a comparison GIF on the same clip and a summary table: accuracy measured here on the exported ONNX file, mean model-only latency (batch 1, ONNX Runtime 1.22) and the lowest peak VRAM on a Colab Tesla T4. Reported numbers, input sizes, other hardware and per-runtime VRAM are in each task's README; every number comes from a recorded `accuracy.yaml` / `benchmarks.yaml` with its conditions. `*` = weights license inherited from the repository / release ([docs/licenses.md](docs/licenses.md)). Tables are generated by `python tools/build_readme.py`.</sub>

## Quick start

```bash
pip install -r requirements.txt
python tools/fetch_model.py yolox_s       # download + sha256 check (or export from pinned upstream)
python tools/run_video.py --model yolox_s --input assets/demo.mp4
```

Every tool takes `--model <name>` or `--task <task>`. Finding, benchmarking and evaluating models: [Command-line tools](#command-line-tools).

## Models by task

Open a task for its summary table: license, accuracy measured here, T4 latency and VRAM. Each task's README has the full table, the reported numbers and per-model notes.

![Object detection comparison: D-FINE-N, D-FINE-S, DEIM-D-FINE-S, RT-DETRv4-S, RF-DETR-S, YOLO26n on the same clip](assets/object_detection_comparison.gif)

<sub>Current real-time SOTA, small sizes: same frames, same tile size, six models ([line-up](object_detection/comparison.yaml), [why these](docs/sota/object_detection.md)). Regenerate with `python tools/make_comparison.py --task object_detection --input assets/demo.mp4`.
Video: "Road traffic on Stritarjeva street" by Sounds of Changes, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Road_traffic_on_Stritarjeva_street.webm) — trimmed, scaled, and annotated with model outputs ([details](assets/README.md)).</sub>

<details>
<summary><b>Object detection</b></summary>

<!-- BEGIN:object_detection_summary -->
| Model | License<br>code / weights | COCO AP<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [RT-DETRv4-M](object_detection/rtdetrv4_m) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **53.5** | 8.7 | 26.9 | 383 MB (Tiny) |
| [RF-DETR-S](object_detection/rfdetr_s) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **52.6** | 5.6 | 24.7 | 433 MB (Tiny) |
| [RT-DETRv4-S](object_detection/rtdetrv4_s) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **49.6** | 6.8 | 16.8 | 335 MB (Tiny) |
| [DEIM-D-FINE-S](object_detection/deim_dfine_s) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **48.7** | 6.2 | 16.7 | 335 MB (Tiny) |
| [D-FINE-S](object_detection/dfine_s) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **48.3** | 6.8 | 17.3 | 335 MB (Tiny) |
| [RF-DETR-N](object_detection/rfdetr_n) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **47.9** | 3.7 | 13.2 | 355 MB (Tiny) |
| [RT-DETR-R18](object_detection/rtdetr_r18vd) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **46.2** | 6.7 | 23.1 | 361 MB (Tiny) |
| [OWLv2-B/16](object_detection/owlv2_b16) 🔤 | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **45.7** | 84.5 | 510.2 | 763 MB (Tiny) |
| [D-FINE-N](object_detection/dfine_n) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **42.6** | 5.4 | 9.8 | 219 MB (Tiny) |
| [YOLOX-S](object_detection/yolox_s) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **40.3** | 5.4 | 11.2 | 249 MB (Tiny) |
| [YOLO26n](object_detection/yolo26n) | 🟡 AGPL-3.0 / 🟡 AGPL-3.0 | **40.0** | 4.5 | 8.3 | 247 MB (Tiny) |
| [YOLO11n](object_detection/yolo11n) | 🟡 AGPL-3.0 / 🟡 AGPL-3.0* | **38.6** | 4.9 | 7.2 | 239 MB (Tiny) |
| [SSDLite320-MobileNetV3](object_detection/ssdlite320_mobilenet_v3_large) | 🟢 BSD-3-Clause / ⚪ unknown | **21.1** | – | 20.9 | 249 MB (Tiny) |
| [LLMDet-T](object_detection/llmdet_tiny) 🔤 ⚠️ | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **1.5** | 172.0 | 728.6 | 1435 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [object_detection/README.md](object_detection/README.md)</sub>
<!-- END:object_detection_summary -->

🔤 open-vocabulary (prompted with the 80 COCO class names, zero-shot AP) · ⚠️ known issue, see the model's `model.yaml`. Graphs differ in how much post-processing they contain, so compare latency together with `e2e_ms_mean` in `benchmarks.yaml`.

How these models relate to the current state of the art, and which models are planned next: [docs/sota/object_detection.md](docs/sota/object_detection.md) (surveyed 2026-09-30).

</details>

<details>
<summary><b>Depth estimation</b></summary>

![Depth estimation comparison on the same clip](assets/depth_estimation_comparison.gif)

<!-- BEGIN:depth_estimation_summary -->
| Model | License<br>code / weights | NYUv2 AbsRel ↓<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [Depth-Anything-V2-B](depth_estimation/depth_anything_v2_base) | 🟢 Apache-2.0 / 🔴 CC-BY-NC-4.0 | **0.06** | 48.1 | 297.3 | 697 MB (Tiny) |
| [Depth-Anything-V2-S](depth_estimation/depth_anything_v2_small) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **0.064** | 18.9 | 119.4 | 495 MB (Tiny) |
| [MoGe-2-S](depth_estimation/moge2_vits) | 🟢 MIT / 🟢 MIT | **0.067** | – | 203.4 | 1503 MB (Tiny) |
| [Depth-Anything-3-S](depth_estimation/depth_anything_3_small) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **0.102** | 5.2 | 22.1 | 447 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [depth_estimation/README.md](depth_estimation/README.md)</sub>
<!-- END:depth_estimation_summary -->

Depth-Anything-3-S is the newest (2025-11). Depth-Anything-V2-S and -B share code and architecture, but only **S** has Apache-2.0 weights — **B** is CC-BY-NC-4.0. Relative outputs are per-frame normalised in the GIF. Survey: [docs/sota/depth_estimation.md](docs/sota/depth_estimation.md).

</details>

<details>
<summary><b>Segmentation</b></summary>

![Segmentation comparison on the same clip](assets/segmentation_comparison.gif)

<!-- BEGIN:segmentation_summary -->
| Model | License<br>code / weights | COCO mask AP<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [RF-DETR-Seg-N](segmentation/rfdetr_seg_n) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **40.1** | 5.1 | 21.0 | 407 MB (Tiny) |
| [SAM2.1-Hiera-T](segmentation/sam21_hiera_tiny) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **35.5** | 55.3 | 169.1 | 1123 MB (Tiny) |
| [EdgeTAM](segmentation/edgetam) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **33.9** | 28.8 | 79.3 | 801 MB (Tiny) |
| [Mask2Former-SwinT (ADE20K)](segmentation/mask2former_swin_t_ade) | 🟢 MIT / 🟢 MIT* | – | 42.2 | 108.2 | 573 MB (Tiny) |
| [SegFormer-B0 (ADE20K)](segmentation/segformer_b0_ade) | 🔴 NVIDIA-NC / 🔴 NVIDIA-NC* | – | 6.3 | 13.8 | 461 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [segmentation/README.md](segmentation/README.md)</sub>
<!-- END:segmentation_summary -->

Instance (RF-DETR-Seg) and semantic (ADE20K, 150 classes) models side by side. SegFormer-B0 is tiny and has a ready-made ONNX on the Hub, but its code **and** weights are NVIDIA non-commercial — it is here as a license-trap example. Survey: [docs/sota/segmentation.md](docs/sota/segmentation.md).

</details>

<details>
<summary><b>Pose estimation</b></summary>

![Pose estimation comparison on the same clip](assets/pose_estimation_comparison.gif)

<!-- BEGIN:pose_estimation_summary -->
| Model | License<br>code / weights | COCO keypoint AP<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [RTMPose-s](pose_estimation/rtmpose_s) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **68.0** | 6.3 | 13.0 | 361 MB (Tiny) |
| [RTMO-s](pose_estimation/rtmo_s) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **67.9** | 5.5 | 13.6 | 269 MB (Tiny) |
| [YOLO26n-pose](pose_estimation/yolo26n_pose) | 🟡 AGPL-3.0 / 🟡 AGPL-3.0 | **57.0** | 4.5 | 10.0 | 237 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [pose_estimation/README.md](pose_estimation/README.md)</sub>
<!-- END:pose_estimation_summary -->

COCO-17 keypoints. Speed cells are model-only ms / FPS plus end-to-end ms per frame (pre/post-processing included; for top-down RTMPose that means D-FINE-N person detection plus one batched pass over every person crop in the demo frame). RTMPose's measured AP also covers the whole pipeline with D-FINE-N boxes; RTMO and YOLO26n-pose are one-stage. The mmpose ONNX files are **Body7** weights (7 datasets, each with its own terms). Survey: [docs/sota/pose_estimation.md](docs/sota/pose_estimation.md).

</details>

<details>
<summary><b>Optical flow</b></summary>

![Optical flow comparison on the same clip](assets/optical_flow_comparison.gif)

<!-- BEGIN:optical_flow_summary -->
| Model | License<br>code / weights | Sintel final EPE ↓<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [NeuFlow-v2](optical_flow/neuflow_v2) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **2.777** | 16.5 | 40.4 | 523 MB (Tiny) |
| [SEA-RAFT-S](optical_flow/sea_raft_s) | 🟢 BSD-3-Clause / 🟢 BSD-3-Clause | **3.586** | 27.8 | 103.2 | 579 MB (Tiny) |
| [SEA-RAFT-M](optical_flow/sea_raft_m) | 🟢 BSD-3-Clause / 🟢 BSD-3-Clause | **3.714** | 40.1 | 160.5 | 603 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [optical_flow/README.md](optical_flow/README.md)</sub>
<!-- END:optical_flow_summary -->

Dense two-frame flow, previous frame → current frame; colour = direction, saturation = magnitude (≥ 20 px fully saturated), blended over the grayscale frame. All three checkpoints were trained without Sintel, so the Sintel-train EPE is zero-shot; upstream evaluates at the native 1024×436, the measured column runs the deployed fixed 432×768 graph. **Every released flow checkpoint is trained on FlyingChairs / FlyingThings3D, whose terms are research-only** — the code and weights licenses do not change that. Survey: [docs/sota/optical_flow.md](docs/sota/optical_flow.md).

</details>

<details>
<summary><b>Super-resolution (x4)</b></summary>

![Super-resolution comparison on the same clip](assets/super_resolution_comparison.gif)

<!-- BEGIN:super_resolution_summary -->
| Model | License<br>code / weights | Urban100 PSNR-Y<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [SAFMN-x4](super_resolution/safmn_x4) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **25.98** | 14.7 | 27.3 | 299 MB (Tiny) |
| [Real-ESRGAN-x4plus](super_resolution/real_esrgan_x4plus) | 🟢 BSD-3-Clause / 🟢 BSD-3-Clause* | **22.67** | 203.5 | 541.4 | 881 MB (Tiny) |
| [realesr-general-x4v3](super_resolution/realesr_general_x4v3) | 🟢 BSD-3-Clause / 🟢 BSD-3-Clause* | **22.52** | 12.9 | 35.6 | 219 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [super_resolution/README.md](super_resolution/README.md)</sub>
<!-- END:super_resolution_summary -->

Each tile is a zoomed crop: left half bicubic upscaling of the low-resolution input, right half the model. Video runs and benchmarks downscale every frame to 320×180 (bicubic) and upscale it x4 to 1280×720; the graphs themselves take any size. PSNR-Y follows BasicSR (BT.601 Y, 4 px border). The Real-ESRGAN models are GAN-trained for real-world images, so PSNR is not their target. **DIV2K (in DF2K) is "for academic research purpose only"** — permissive code and weights do not change the training-data terms. Survey: [docs/sota/super_resolution.md](docs/sota/super_resolution.md).

</details>

<details>
<summary><b>Background removal / matting</b></summary>

![Background removal comparison on the same clip](assets/background_removal_comparison.gif)

<!-- BEGIN:background_removal_summary -->
| Model | License<br>code / weights | DIS-VD S-measure<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [BEN2-Base](background_removal/ben2_base) | 🟢 MIT / 🟢 MIT | **0.895** | 161.8 | 559.9 | 1525 MB (Tiny) |
| [BiRefNet-lite](background_removal/birefnet_lite) | 🟢 MIT / 🟢 MIT | **0.882** | 93.2 | 591.9 | 1471 MB (Tiny) |
| [RVM-MobileNetV3](background_removal/rvm_mobilenetv3) | 🟡 GPL-3.0 / 🟡 GPL-3.0* | – | – | 16.6 | 337 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [background_removal/README.md](background_removal/README.md)</sub>
<!-- END:background_removal_summary -->

Predicted alpha composited over a solid green background. BiRefNet-lite and BEN2 are single-image dichotomous-segmentation models (any salient object, 1024×1024 input); RVM is a recurrent *human* video matting model (source resolution, state carried across frames), so DIS-VD — a general-object benchmark — is outside what it was trained for. **DIS5K, used by BiRefNet and BEN2, is non-commercial**; RMBG-2.0 (same architecture as BiRefNet) has CC BY-NC 4.0 weights and is not included. Survey: [docs/sota/background_removal.md](docs/sota/background_removal.md).

</details>

<details>
<summary><b>Face detection</b></summary>

![Face detection comparison on the same clip](assets/face_detection_comparison.gif)

<!-- BEGIN:face_detection_summary -->
| Model | License<br>code / weights | WIDER FACE hard AP<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [RetinaFace-MV2](face_detection/retinaface_mv2) | 🟢 MIT / 🟢 MIT* | **83.73** | 6.6 | 20.2 | 439 MB (Tiny) |
| [SCRFD-10G](face_detection/scrfd_10g) | 🟢 MIT / 🔴 InsightFace-NC | **82.23** | 5.4 | 10.9 | 263 MB (Tiny) |
| [YuNet-n](face_detection/yunet_n) | 🟢 BSD-3-Clause / 🟢 BSD-3-Clause* | **81.51** | 4.5 | 7.8 | 203 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [face_detection/README.md](face_detection/README.md)</sub>
<!-- END:face_detection_summary -->

Boxes plus five landmarks; the strip at the bottom of each tile enlarges the highest-scoring faces (faces in the demo clip are ~10 px tall). YuNet and RetinaFace run at the source resolution, SCRFD at 640×640 (its graph's outputs are fixed), each as in its upstream WIDER FACE protocol. **WIDER FACE — the training set of all three — is CC BY-NC-ND**, and **InsightFace's pretrained models (SCRFD) are non-commercial research only**; mirrors that relabel SCRFD as MIT contradict upstream. Survey: [docs/sota/face_detection.md](docs/sota/face_detection.md).

</details>

<details>
<summary><b>OCR (scene text)</b></summary>

![OCR comparison on the same clip](assets/ocr_comparison.gif)

<!-- BEGIN:ocr_summary -->
| Model | License<br>code / weights | ICDAR2015 end-to-end H-mean<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [PP-OCRv6-small](ocr/ppocrv6_small) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **30.5** | 9.0 | 21.0 | 429 MB (Tiny) |
| [PP-OCRv5-mobile-EN](ocr/ppocrv5_mobile_en) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **25.8** | 5.0 | 13.0 | 353 MB (Tiny) |
| [PP-OCRv6-tiny](ocr/ppocrv6_tiny) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **21.7** | 6.8 | 12.8 | 371 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [ocr/README.md](ocr/README.md)</sub>
<!-- END:ocr_summary -->

Detection (DB) + recognition (CTC) pipelines from PaddleOCR's official ONNX files, re-implemented pre/post-processing (no Paddle dependency). Speed cells: model-only = text detector; end-to-end = detection + cropping + batched recognition of every line in the demo frame. The reported numbers are PaddleOCR's own multi-scenario benchmark, not ICDAR; the measured ICDAR2015 numbers are zero-shot and penalise line-level detectors, since ICDAR2015 annotates single words. Survey: [docs/sota/ocr.md](docs/sota/ocr.md).

</details>

<details>
<summary><b>Feature matching</b></summary>

![Feature matching comparison on the same clip](assets/feature_matching_comparison.gif)

<!-- BEGIN:feature_matching_summary -->
| Model | License<br>code / weights | HPatches H-AUC@3px<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [RaCo-ALIKED+LightGlue](feature_matching/raco_aliked_lightglue) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **70.1** | 71.3 | 1808.2 | 993 MB (Tiny) |
| [SuperPoint+LightGlue](feature_matching/superpoint_lightglue) | 🟢 Apache-2.0 / 🔴 MagicLeap-NC | **68.0** | 30.8 | 82.3 | 865 MB (Tiny) |
| [DISK+LightGlue](feature_matching/disk_lightglue) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **60.5** | 63.8 | 214.3 | 1091 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [feature_matching/README.md](feature_matching/README.md)</sub>
<!-- END:feature_matching_summary -->

Sparse keypoints + LightGlue between consecutive frames (each line: previous → current position, colour = match score). End-to-end ONNX pipelines from [fabio-sim/LightGlue-ONNX](https://github.com/fabio-sim/LightGlue-ONNX), 1024 keypoints, 448×800 per frame for video. HPatches uses the glue-factory protocol (short side 480, weighted DLT, corner-error AUC). **SuperPoint's weights are Magic Leap non-commercial** — included only as the classic reference; RaCo-ALIKED and DISK are permissive end to end. Survey: [docs/sota/feature_matching.md](docs/sota/feature_matching.md).

</details>

<details>
<summary><b>Multi-object tracking</b></summary>

![Tracking comparison on the same clip](assets/tracking_comparison.gif)

<!-- BEGIN:tracking_summary -->
| Model | License<br>code / weights | MOT17-train HOTA<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [ByteTrack](tracking/bytetrack) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **40.6** | 6.1 | 18.2 | 335 MB (Tiny) |
| [BoT-SORT](tracking/botsort) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **39.6** | 6.1 | 17.9 | 335 MB (Tiny) |
| [OC-SORT](tracking/ocsort) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **37.0** | 6.1 | 18.1 | 335 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [tracking/README.md](tracking/README.md)</sub>
<!-- END:tracking_summary -->

Tracking by detection on D-FINE-S person boxes (Apache-2.0 detector, COCO-only). The three trackers are implemented from scratch in NumPy for this repository (`tools/mlmc/tracking.py`, Apache-2.0) from the papers and published defaults — the popular reference code is MIT but its Kalman filter comes from GPL-3.0 DeepSORT, and the common libraries (boxmot, Ultralytics) are AGPL-3.0. Speed cells: model-only = detector; end-to-end = detector + tracker. MOT17-train numbers use our COCO detector, so they compare trackers here, not with the MOTChallenge leaderboard (MOT-trained detectors). Survey: [docs/sota/tracking.md](docs/sota/tracking.md).

</details>

<details>
<summary><b>Image classification</b></summary>

![Image classification comparison on the same clip](assets/image_classification_comparison.gif)

<!-- BEGIN:image_classification_summary -->
| Model | License<br>code / weights | ImageNetV2 top-1<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [SigLIP2-B/16 (zero-shot)](image_classification/siglip2_b16_224) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **70.51** | 3.4 | 15.5 | 575 MB (Tiny) |
| [RepViT-M1.1](image_classification/repvit_m1_1) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **70.29** | 1.7 | 2.6 | 175 MB (Tiny) |
| [MobileNetV4-Conv-M](image_classification/mobilenetv4_conv_medium) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **68.9** | 1.4 | 2.3 | 183 MB (Tiny) |
| [MobileNetV4-Conv-S](image_classification/mobilenetv4_conv_small) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **60.96** | 1.0 | 1.5 | 149 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [image_classification/README.md](image_classification/README.md)</sub>
<!-- END:image_classification_summary -->

ImageNet-1k classes, top-5 per frame. Supervised models use timm's evaluation transform (shorter side to size / crop_pct, bicubic, centre crop); SigLIP 2 classifies zero-shot by cosine similarity with precomputed text embeddings of the 1000 class prompts. Measured on ImageNetV2 matched-frequency (ImageNet-1k val is gated behind its terms of access). **Every supervised checkpoint is trained on ImageNet-1k, whose terms are non-commercial research** — permissive weight tags do not change that (timm's own README says so); ConvNeXt V2 (CC BY-NC), FastViT and MobileCLIP (Apple research licenses) are not included. Survey: [docs/sota/image_classification.md](docs/sota/image_classification.md).

</details>

<details>
<summary><b>Point tracking</b></summary>

![Point tracking comparison on the same clip](assets/point_tracking_comparison.gif)

<!-- BEGIN:point_tracking_summary -->
| Model | License<br>code / weights | TAP-Vid DAVIS AJ<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [BootsTAPIR-online](point_tracking/bootstapir_online) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **59.3** | 200.9 | – | 1975 MB (Tiny) |
| [BootsTAPIR-online-fast](point_tracking/bootstapir_online_fast) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **53.9** | 51.8 | – | 881 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [point_tracking/README.md](point_tracking/README.md)</sub>
<!-- END:point_tracking_summary -->

Tracking any point (TAP), causally frame by frame: a 16×16 grid of points is placed on the first frame and followed with short trails (occluded points hidden). Online BootsTAPIR (DeepMind, Apache-2.0 code and weights) exported as a query-feature encoder plus a per-frame graph with causal state; the fast variant uses 1 refinement iteration instead of 4. **CoTracker2/3 (Meta) are CC BY-NC 4.0** and TAPTR / DELTA are non-commercial, so they are not included. Survey: [docs/sota/point_tracking.md](docs/sota/point_tracking.md).

</details>

<details>
<summary><b>Image captioning</b></summary>

![Image captioning comparison on the same clip](assets/image_captioning_comparison.gif)

<!-- BEGIN:image_captioning_summary -->
| Model | License<br>code / weights | COCO CIDEr<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [Florence-2-base](image_captioning/florence2_base) | 🟢 MIT / 🟢 MIT | **123.6** | 40.5 | 154.0 | 1617 MB (Tiny) |
| [SmolVLM-256M](image_captioning/smolvlm_256m) | 🟢 Apache-2.0 / 🟢 Apache-2.0 | **45.5** | – | 83.2 | 1707 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [image_captioning/README.md](image_captioning/README.md)</sub>
<!-- END:image_captioning_summary -->

Small vision-language models run from plain ONNX Runtime + `tokenizers` (no transformers at run time): vision encoder, token embeddings and a merged decoder with KV cache, greedy decoding. Speed cells: model-only = vision encoder; end-to-end = the whole caption. Florence-2 is a captioning-trained encoder-decoder (`<CAPTION>` task); SmolVLM is a chat model prompted for one short sentence, so its COCO CIDEr is not comparable with caption-trained models. Excluded for licensing: Qwen2.5-VL-3B (Qwen research license), PaliGemma (Gemma terms), FastVLM / MobileCLIP (Apple research license), LFM2-VL (revenue cap). Survey: [docs/sota/image_captioning.md](docs/sota/image_captioning.md).

</details>

<details>
<summary><b>Whole-body pose</b></summary>

![Whole-body pose comparison on the same clip](assets/wholebody_pose_comparison.gif)

<!-- BEGIN:wholebody_pose_summary -->
| Model | License<br>code / weights | COCO-WholeBody whole AP<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [RTMW-l-384](wholebody_pose/rtmw_l_384) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **68.8** | 42.8 | 175.4 | 703 MB (Tiny) |
| [DWPose-m](wholebody_pose/dwpose_m) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **59.3** | 10.3 | 36.5 | 497 MB (Tiny) |
| [DWPose-s](wholebody_pose/dwpose_s) | 🟢 Apache-2.0 / 🟢 Apache-2.0* | **52.0** | 7.7 | 18.8 | 371 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [wholebody_pose/README.md](wholebody_pose/README.md)</sub>
<!-- END:wholebody_pose_summary -->

COCO-WholeBody 133 keypoints (body, feet, 68 face, 2x21 hand) from official mmpose ONNX files, top-down on D-FINE-N person boxes (same runner as RTMPose-s). **COCO-WholeBody is research / non-commercial only, and RTMW's Cocktail14 adds more non-commercial sets (Human-Art, LaPa, InterHand2.6M)** — the Apache-2.0 code and weights do not lift that. Note: the mmpose README's "RTMW-m" ONNX link points to an s-width model. Survey: [docs/sota/wholebody_pose.md](docs/sota/wholebody_pose.md).

</details>

<details>
<summary><b>Visual place recognition</b></summary>

![Place recognition comparison on the same clip](assets/place_recognition_comparison.gif)

<!-- BEGIN:place_recognition_summary -->
| Model | License<br>code / weights | SPED R@1<br>(measured) | T4 TensorRT FP16<br>ms | T4 CUDA FP32<br>ms | Peak VRAM<br>(T4, lowest) |
|---|---|--:|--:|--:|--:|
| [MegaLoc](place_recognition/megaloc) | 🟢 MIT / 🟢 MIT | **90.3** | 9.1 | 43.3 | 793 MB (Tiny) |
| [CosPlace-R50](place_recognition/cosplace_r50) | 🟢 MIT / 🟢 MIT* | **71.8** | 3.7 | 22.4 | 349 MB (Tiny) |
| [EigenPlaces-R50](place_recognition/eigenplaces_r50) | 🟢 MIT / 🟢 MIT* | **70.2** | 3.7 | 21.9 | 349 MB (Tiny) |

<sub>Full table (reported numbers, inputs, every measured run) and per-model notes: [place_recognition/README.md](place_recognition/README.md)</sub>
<!-- END:place_recognition_summary -->

Global image descriptors for retrieval / SLAM loop closure; the GIF insets the most similar frame at least 1 s earlier. CosPlace and EigenPlaces are exported from the official code (the ONNX accepts any input size; evaluation at native resolution); MegaLoc is the official ONNX. **Every released VPR model is trained on research-only or non-commercial data** (SF-XL research form, GSV-Cities CC BY-NC-ND, MSLS, ScanNet terms) — MIT code and weights notwithstanding; SALAD / CliqueMining are GPL-3.0 and MixVPR has no license. Survey: [docs/sota/place_recognition.md](docs/sota/place_recognition.md).

</details>

## The browser demo

Run 24 of the models on **your own phone or PC** — object detection, face detection, pose and whole-body pose, classification, depth (MoGe-2's point map in 3D, saved as PLY), background removal, text recognition (OCR, Japanese included), tap-to-cut-out segmentation (SAM 2), scene parsing and ×4 super-resolution, plus **pipelines** that chain them (face blur; people counting, ByteTrack vs OC-SORT side by side; a workout rep counter for squats, push-ups and curls; a labelled 3D point cloud), each stage timed and the license of the whole chain shown — with ONNX Runtime Web (WebAssembly on any device, WebGPU where available), on the sample clip, your camera or your own photos. Nothing is uploaded. Compare two models side by side on the same frame, record what you see to a video, or press **⏱ Benchmark** to measure how fast each model runs on your device and copy the table. Install it as an app and it works offline with the models you have already run.

```bash
python -m http.server 8000      # from the repository root, then open http://localhost:8000/web/
```

The same page is published to GitHub Pages by [`.github/workflows/pages.yml`](.github/workflows/pages.yml). The JavaScript pre/post-processing is a port of each Python runner and is checked against it (same detections, depth correlation ≥ 0.9997), in CI by browser tests ([tests/web/](tests/web/README.md)): [web/README.md](web/README.md).

## Find a model

```console
$ python tools/find_models.py --task object_detection --license permissive --max-latency-ms 20
model         license (code / weights)      hardware          runtime           latency  peak VRAM
deim_dfine_s  🟢 Apache-2.0 / 🟢 Apache-2.0*  Tesla T4 (Colab)  onnxruntime-cuda  16.7 ms  335 MB
dfine_n       🟢 Apache-2.0 / 🟢 Apache-2.0   Tesla T4 (Colab)  onnxruntime-cuda  9.8 ms   219 MB
dfine_s       🟢 Apache-2.0 / 🟢 Apache-2.0   Tesla T4 (Colab)  onnxruntime-cuda  17.3 ms  335 MB
rfdetr_n      🟢 Apache-2.0 / 🟢 Apache-2.0   Tesla T4 (Colab)  onnxruntime-cuda  13.2 ms  355 MB
rtdetrv4_s    🟢 Apache-2.0 / 🟢 Apache-2.0*  Tesla T4 (Colab)  onnxruntime-cuda  16.8 ms  335 MB
yolox_s       🟢 Apache-2.0 / 🟢 Apache-2.0*  Tesla T4 (Colab)  onnxruntime-cuda  11.2 ms  249 MB

* = license inherited from the repository/release; weights have no separate license statement.
```

Filters: `--task`, `--license {permissive,copyleft,restricted}` (applies to code **and** weights; `unknown` never matches), `--max-vram-mb` / `--vram-tier`, `--hardware-class`, `--runtime`, `--max-latency-ms`.
Hardware filters only match **measured** records — nothing is assumed to fit without a benchmark.

## Command-line tools

```bash
pip install -r requirements.txt          # onnxruntime-gpu, opencv, pyyaml, nvidia-ml-py, torch...

# Every tool takes --task <task> or --model <name>; object detection is shown here,
# the other 15 tasks work the same way (e.g. --task depth_estimation, --model megaloc).

# 1. get the ONNX files (download + sha256 check, or export from pinned upstream)
python tools/fetch_model.py --task object_detection
#    Some exporters need extra packages; keep each in its own venv and pass --python
#    (instructions at the top of each model's export.py):
#      yolo11n, yolo26n            -> ultralytics (AGPL-3.0)
#      deim_dfine_s, rtdetrv4_*    -> upstream repo deps (tensorboard, faster-coco-eval, calflops, gdown)
#      rfdetr_*                    -> rfdetr==1.11.0
#    e.g. python tools/fetch_model.py yolo26n --python .venv-ultralytics/Scripts/python

# 2. run one model on a video -> outputs/object_detection/<model>/<clip>/{annotated.mp4,detections.jsonl}
python tools/run_video.py --model yolox_s --input assets/demo.mp4

#    open-vocabulary models take free-text prompts (OWLv2):
python tools/run_video.py --model owlv2_b16 --input assets/demo.mp4 --prompts "delivery van,pedestrian,street lamp"

# 3. rebuild the comparison GIF
python tools/make_comparison.py --task object_detection --input assets/demo.mp4

# 4. benchmark on your machine and contribute the record
#    (--provider cpu | cuda | tensorrt | tensorrt-fp16)
python tools/benchmark.py --task object_detection --provider cuda \
    --hardware-label "RTX 4060 Laptop" --hardware-class gaming_laptop

# 5. measure accuracy of the exported artifact (COCO val2017, pycocotools)
python tools/evaluate.py --task object_detection --coco-root /data/coco

# 6. regenerate tables, validate metadata
python tools/build_readme.py && python tools/validate.py
```

## Principles

1. **Compare, don't hoard.** A small number of models with comparable, trustworthy information beats a large number of opaque files.
2. **License per component.** Source code, pretrained weights, training data and runtime dependencies are recorded separately, each with an evidence link. When upstream says nothing, we write `unknown` — we never infer "commercial use OK".
3. **No number without conditions.** VRAM, latency and FPS are only written by [`tools/benchmark.py`](tools/benchmark.py), together with hardware, runtime, precision, batch size, input shape and the artifact's SHA-256. Nothing is estimated.
4. **Reproducible from source.** Each model pins the upstream commit and either downloads a hash-checked file or runs an `export.py`. `weights/provenance.json` records where every artifact came from.
5. **Attributes, not folders.** License, VRAM, hardware, runtime and precision are metadata, not directory levels, so a model never has to be in two places.

### VRAM tiers

| Tier | Peak VRAM | Typical hardware |
|---|---|---|
| Tiny | ≤ 2 GB | Edge devices, iGPU, any discrete GPU |
| Light | ≤ 4 GB | Low-end GPUs, affordable laptops |
| Consumer | ≤ 8 GB | Gaming laptops, mainstream desktop GPUs |
| Performance | ≤ 16 GB | Upper consumer desktop GPUs |
| Large | ≤ 24 GB | High-end consumer GPUs |
| Huge | > 24 GB | Workstation / data center |

A tier is a property of a **measurement**, not of a model: the same model can be Tiny at FP16/batch 1 and Consumer at FP32/batch 16. See [docs/hardware.md](docs/hardware.md).

## Layout

```text
ml_model_collection/
├── <task>/                  one directory per task (object_detection/, depth_estimation/, ... 16 in total)
│   ├── README.md            full comparison table, provenance, per-model notes, evaluation protocol
│   ├── comparison.yaml      line-up and settings of the comparison GIF
│   └── <model>/
│       ├── model.yaml       curated metadata: source, licenses, artifacts, reported accuracy
│       ├── benchmarks.yaml  measured speed / VRAM (generated by tools/benchmark.py)
│       ├── accuracy.yaml    measured accuracy of the artifact (generated by tools/evaluate.py)
│       ├── <runner>.py      ONNX pre/post-processing -> the task's common output type
│       ├── export.py        how the ONNX file is produced (if not downloaded)
│       └── weights/         fetched artifacts + provenance.json (git-ignored)
├── assets/                  demo clip + generated comparison GIFs (with attribution)
├── docs/                    licenses, hardware / VRAM, metadata, adding a model, SOTA surveys (docs/sota/)
├── web/                     in-browser demo (ONNX Runtime Web); catalog.json generated by tools/build_web_catalog.py
├── tests/                   pytest for tools/; tests/web/: Playwright browser tests of web/ (CI)
└── tools/                   fetch, run, compare, benchmark, evaluate, find, validate, build_readme, build_web_catalog
    └── mlmc/                shared library: catalog, per-task output types, renderers, metrics
```

Each task's runner file name and output type are listed in `tools/mlmc/catalog.py` ([docs/metadata.md](docs/metadata.md)).

## Contributing

Adding a model or a benchmark on your hardware is the most useful contribution — see [docs/adding_a_model.md](docs/adding_a_model.md).

## License

The code and documentation in this repository are licensed under [Apache-2.0](LICENSE).
**Models are not.** Each model keeps its upstream licenses — check the code *and* weights license of every model before use. Nothing in this repository is legal advice.
