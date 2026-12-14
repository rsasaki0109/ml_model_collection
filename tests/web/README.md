# Browser tests (web/)

Playwright + Chromium tests for the in-browser demo, run by
[`.github/workflows/web.yml`](../../.github/workflows/web.yml) on every pull request
that touches `web/`, the web catalog or a runner.

| Spec | Checks |
|---|---|
| `parity.spec.mjs` | The JavaScript runners reproduce the Python runners on `fixtures/frame.png` (a 1280×720 frame of `assets/demo.mp4`): same number of detections, matched box IoU ≥ 0.99 and score difference ≤ 0.01, mean distance ≤ 3 px over the keypoints Python gives confidence > 0.5 (the golden files carry keypoint scores), same top-1 class and top-5 probabilities within 0.01, mask correlation ≥ 0.999. Models: YuNet-n, MobileNetV4-Conv-S, YOLOX-S, YOLO26n-pose, RVM-MobileNetV3. The OCR models (PP-OCRv5-mobile-EN, PP-OCRv6-small, PP-OCRv6-tiny) run on `fixtures/ocr_text.png` (English and Japanese lines, one slanted): same lines in the same order, polygon IoU ≥ 0.9, and for every line Python reads with confidence ≥ 0.9 the same text with score difference ≤ 0.05. EdgeTAM and SAM2.1-Hiera-T are prompted with the points in `make_golden.py` (`PROMPTS`, through `window.mlmcPrompt`): mask IoU ≥ 0.98 and predicted IoU within 0.02 of the Python runner's `segment(points=...)`. Super-resolution (realesr-general-x4v3, SAFMN-x4): PSNR ≥ 40 dB on a 160×90 sample grid; SegFormer-B0: ≥ 99 % of a 320×180 sample grid in the same class; DWPose-s: as pose (person boxes IoU ≥ 0.97, as they come from D-FINE-N's float32 web copy). |
| `ui.spec.mjs` | Compare mode (two models, split results, toggle off), benchmark (one model, Markdown copy), language switch, offline use after "Make available offline" (reload with the network off, run a saved model, unsaved models refused), OCR (lines listed, copy button puts the text on the clipboard), tap to cut out (taps on the canvas, exclude by right-click / − mode, undo, PNG download), upscale / scene parsing / whole body (zoom, PNG download, tap names a region, 133 keypoints). Desktop and Pixel 7 viewports. |

Every test also fails on any uncaught page error, and fails at once with the message when the page shows an error toast (for example a download refused with HTTP 429).

```bash
# models the browser cannot download directly are staged as on GitHub Pages
M="yolox_s yolo26n_pose rvm_mobilenetv3 dfine_n dwpose_s realesr_general_x4v3 safmn_x4 segformer_b0_ade"
for m in $M; do python tools/fetch_model.py $m; done   # D-FINE-N, SR and SegFormer are exported: torch + transformers
python tools/build_web_catalog.py --stage web/models --only $M

cd tests/web
npm ci
npx playwright install chromium
npx playwright test               # serves the repository root on 127.0.0.1:8765
```

The reference outputs in `golden/` come from the Python runners
(`python tests/web/make_golden.py`, needs onnxruntime, pyclipper for OCR, and the fetched models);
regenerate them when a runner or the fixture changes, and say so in the pull request.
