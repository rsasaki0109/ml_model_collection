# Browser tests (web/)

Playwright + Chromium tests for the in-browser demo, run by
[`.github/workflows/web.yml`](../../.github/workflows/web.yml) on every pull request
that touches `web/`, the web catalog or a runner.

| Spec | Checks |
|---|---|
| `parity.spec.mjs` | The JavaScript runners reproduce the Python runners on `fixtures/frame.png` (a 1280×720 frame of `assets/demo.mp4`): same number of detections, matched box IoU ≥ 0.99 and score difference ≤ 0.01, keypoints within 3 px, same top-1 class and top-5 probabilities within 0.01, mask correlation ≥ 0.999. Models: YuNet-n, MobileNetV4-Conv-S, YOLOX-S, YOLO26n-pose, RVM-MobileNetV3. The OCR models (PP-OCRv5-mobile-EN, PP-OCRv6-small, PP-OCRv6-tiny) run on `fixtures/ocr_text.png` (English and Japanese lines, one slanted): same lines in the same order, polygon IoU ≥ 0.9, and for every line Python reads with confidence ≥ 0.9 the same text with score difference ≤ 0.05. EdgeTAM and SAM2.1-Hiera-T are prompted with the points in `make_golden.py` (`PROMPTS`, through `window.mlmcPrompt`): mask IoU ≥ 0.98 and predicted IoU within 0.02 of the Python runner's `segment(points=...)`. |
| `ui.spec.mjs` | Compare mode (two models, split results, toggle off), benchmark (one model, Markdown copy), language switch, offline use after "Make available offline" (reload with the network off, run a saved model, unsaved models refused), OCR (lines listed, copy button puts the text on the clipboard), tap to cut out (taps on the canvas, exclude by right-click / − mode, undo, PNG download). Desktop and Pixel 7 viewports. |

Every test also fails on any uncaught page error, and fails at once with the message when the page shows an error toast (for example a download refused with HTTP 429).

```bash
# models the browser cannot download directly are staged as on GitHub Pages
for m in yolox_s yolo26n_pose rvm_mobilenetv3; do python tools/fetch_model.py $m; done
python tools/build_web_catalog.py --stage web/models --only yolox_s yolo26n_pose rvm_mobilenetv3

cd tests/web
npm ci
npx playwright install chromium
npx playwright test               # serves the repository root on 127.0.0.1:8765
```

The reference outputs in `golden/` come from the Python runners
(`python tests/web/make_golden.py`, needs onnxruntime, pyclipper for OCR, and the fetched models);
regenerate them when a runner or the fixture changes, and say so in the pull request.
