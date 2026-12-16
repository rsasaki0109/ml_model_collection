"""Reference outputs of the Python runners for the browser tests.

    python tools/fetch_model.py yunet_n mobilenetv4_conv_small yolox_s yolo26n_pose rvm_mobilenetv3
    python tests/web/make_golden.py            # writes tests/web/golden/<model>.json

The browser tests (tests/web/parity.spec.mjs) run the same models on the same
image (fixtures/frame.png; OCR: fixtures/ocr_text.png) in ONNX Runtime Web and
compare with these files.
SAM 2 models are prompted with the points in PROMPTS (masks run-length encoded).
``bytetrack``: D-FINE-N person detections on the demo clip and the Python ByteTrack's
tracks for them (golden/bytetrack.json; checked in Node by tracker.spec.mjs).
Depth / alpha maps are sampled on a 64 x 36 grid (nearest), as the test does.
Needs onnxruntime and opencv-python; regenerate when a runner or the fixture
changes.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.mlmc.catalog import get_model  # noqa: E402

MODELS = ["yunet_n", "mobilenetv4_conv_small", "yolox_s", "yolo26n_pose", "rvm_mobilenetv3",
          "ppocrv5_mobile_en", "ppocrv6_small", "ppocrv6_tiny", "edgetam", "sam21_hiera_tiny",
          "realesr_general_x4v3", "safmn_x4", "segformer_b0_ade", "dwpose_s"]
# fixture per model (default frame.png); ocr_text.png: rendered English / Japanese lines
FIXTURES = {"ppocrv5_mobile_en": "ocr_text.png", "ppocrv6_small": "ocr_text.png", "ppocrv6_tiny": "ocr_text.png"}
# promptable segmentation: point prompts [x, y, label] on frame.png, one object per case
# (the van; the worker in the orange vest, the cart excluded)
PROMPTS = [[[640, 300, 1]], [[245, 360, 1], [245, 430, 1], [150, 420, 0]]]
GRID = (64, 36)
SR_GRID = (160, 90)     # super-resolution output sampled at these pixel centres (RGB)
SEG_GRID = (320, 180)   # semantic class map sampled likewise


def sample(img: np.ndarray, size) -> str:
    """Nearest samples at the centres of a size[0] x size[1] grid, base64 of uint8 bytes."""
    h, w = img.shape[:2]
    gx, gy = size
    xs = ((np.arange(gx) + 0.5) * w / gx).astype(int)
    ys = ((np.arange(gy) + 0.5) * h / gy).astype(int)
    return base64.b64encode(np.ascontiguousarray(img[ys][:, xs]).astype(np.uint8).tobytes()).decode()


def rle(mask: np.ndarray) -> list:
    """Run lengths of the row-major mask, starting with a run of 0s."""
    flat = mask.ravel().astype(np.int8)
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(bounds).tolist()
    return runs if flat[0] == 0 else [0] + runs


def prompted(runner, frame) -> dict:
    cases = []
    for pts in PROMPTS:
        res = runner.segment(frame, points=[p[:2] for p in pts], labels=[p[2] for p in pts])
        m = res.masks[0]
        cases.append({"points": pts, "score": round(float(res.scores[0]), 4),
                      "area": round(float(m.mean()), 5), "w": m.shape[1], "h": m.shape[0], "rle": rle(m)})
    return {"kind": "mask", "cases": cases}


def grid(values: np.ndarray) -> list:
    v = np.where(np.isfinite(values), values, np.nan).astype(np.float32)
    g = cv2.resize(v, GRID, interpolation=cv2.INTER_NEAREST)
    return [None if not np.isfinite(x) else round(float(x), 5) for x in g.ravel()]


def to_json(res) -> dict:
    r6 = lambda a: [round(float(x), 3) for x in a]  # noqa: E731
    if hasattr(res, "lr"):  # SRImage
        rgb = cv2.cvtColor(res.image, cv2.COLOR_BGR2RGB)
        return {"kind": "sr", "w": rgb.shape[1], "h": rgb.shape[0], "grid": list(SR_GRID), "rgb": sample(rgb, SR_GRID)}
    if hasattr(res, "classes"):  # SemanticMap
        return {"kind": "semantic", "w": res.classes.shape[1], "h": res.classes.shape[0], "grid": list(SEG_GRID),
                "classes": sample(res.classes, SEG_GRID)}
    if hasattr(res, "labels") and hasattr(res, "boxes"):
        return {"kind": "boxes", "items": [{"box": r6(b), "score": round(float(s), 4), "label": lab}
                                           for b, s, lab in zip(res.boxes, res.scores, res.labels)]}
    if hasattr(res, "landmarks"):
        return {"kind": "faces", "items": [{"box": r6(b), "score": round(float(s), 4)}
                                           for b, s in zip(res.boxes, res.scores)]}
    if hasattr(res, "keypoints"):
        return {"kind": "poses", "items": [{"box": r6(b), "score": round(float(s), 4),
                                            "keypoints": [r6([*k, ks]) for k, ks in zip(kp, kps)]}
                                           for b, s, kp, kps in zip(res.boxes, res.box_scores, res.keypoints, res.scores)]}
    if hasattr(res, "names"):
        return {"kind": "classes", "items": [{"name": n, "score": round(float(s), 5)}
                                             for n, s in zip(res.names, res.scores)]}
    if hasattr(res, "texts"):
        return {"kind": "text", "items": [{"poly": [r6(p) for p in poly], "text": t, "score": round(float(s), 4)}
                                          for poly, t, s in zip(res.polys, res.texts, res.scores)]}
    if hasattr(res, "alpha"):
        return {"kind": "alpha", "grid": grid(res.alpha)}
    if hasattr(res, "values"):
        return {"kind": "depth", "grid": grid(res.values)}
    raise TypeError(f"unknown result type {type(res).__name__}")


# tracker check: D-FINE-N detections on every TRACK_STEP-th frame of the demo clip
# (the browser runs slower than the video), fed to the Python and the JS ByteTrack
TRACK_STEP, TRACK_FRAMES = 3, 50


TRACKERS = ["bytetrack", "ocsort"]


def tracking_golden(out_dir: Path, name: str) -> None:
    """golden/<tracker>.json: per step the person detections (score >= 0.1) and the tracks of
    tools/mlmc/tracking.py's tracker with tracking/<tracker>'s parameters (BoT-SORT is left out:
    its camera-motion compensation uses OpenCV optical flow and RANSAC, not ported)."""
    import yaml
    from tools.mlmc.tracking import ByteTracker, OCSortTracker, _box_from_xysr, _OCTrack

    cfg = yaml.safe_load((ROOT / "tracking" / name / "model.yaml").read_text(encoding="utf-8"))["tracker"]
    det = get_model("dfine_n").load_runner(provider="cpu", score_thr=cfg["det_score_floor"])
    tracker = {"bytetrack": ByteTracker, "ocsort": OCSortTracker}[cfg["algorithm"]](**cfg["params"])

    def box_of(t):  # the reported box, as TrackingRunner.postprocess
        if isinstance(t, _OCTrack):
            return t.last_obs if t.last_obs is not None else _box_from_xysr(t.x)
        return t.box

    cap = cv2.VideoCapture(str(ROOT / "assets" / "demo.mp4"))
    steps, i = [], 0
    while len(steps) < TRACK_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if (i - 1) % TRACK_STEP:
            continue
        d = det(frame)
        keep = [k for k, lab in enumerate(d.labels) if lab == "person"]
        # rounded before tracking, so both trackers see exactly the numbers in the file
        boxes = np.round(np.asarray(d.boxes, np.float64).reshape(-1, 4)[keep], 3)
        scores = np.round(np.asarray(d.scores, np.float64)[keep], 5)
        tracks = tracker.update(boxes, scores, ["person"] * len(keep))
        out = [(t, b) for t in tracks if ((b := np.asarray(box_of(t)))[2] - b[0]) / max(b[3] - b[1], 1e-6)
               <= cfg["aspect_ratio_max"]]
        steps.append({"dets": [{"box": b.tolist(), "score": float(s)} for b, s in zip(boxes, scores)],
                      "tracks": [{"id": int(t.id), "box": np.round(b, 4).tolist()} for t, b in out]})
    data = {"tracker": name, "detector": "dfine_n", "video": "assets/demo.mp4", "step": TRACK_STEP,
            "params": cfg["params"], "aspect_ratio_max": cfg["aspect_ratio_max"], "steps": steps}
    (out_dir / f"{name}.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
    print(f"[{name}] {len(steps)} steps, {max(t['id'] for s in steps for t in s['tracks'])} ids -> golden/{name}.json")


def main() -> None:
    names = sys.argv[1:] or MODELS + TRACKERS
    out_dir = Path(__file__).parent / "golden"
    out_dir.mkdir(exist_ok=True)
    for name in [n for n in names if n in TRACKERS]:
        tracking_golden(out_dir, name)
    names = [n for n in names if n not in TRACKERS]
    for name in names:
        fixture = FIXTURES.get(name, "frame.png")
        frame = cv2.imread(str(Path(__file__).parent / "fixtures" / fixture))
        runner = get_model(name).load_runner(provider="cpu")
        result = prompted(runner, frame) if hasattr(runner, "segment") else to_json(runner(frame))
        data = {"model": name, "image": f"fixtures/{fixture}", "result": result}
        (out_dir / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        print(f"[{name}] {data['result']['kind']} -> golden/{name}.json")


if __name__ == "__main__":
    main()
