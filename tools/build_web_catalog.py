"""Generate the in-browser demo's model catalog (web/catalog.json).

The browser demo (web/, ONNX Runtime Web on WebAssembly or WebGPU) needs, per
model: which JavaScript runner ports its Python pre/post-processing, the
runner's settings, and where the ONNX file can be fetched from. Everything
except the runner mapping below comes from model.yaml, so the demo never
drifts from the curated metadata:

    python tools/build_web_catalog.py          # rewrite web/catalog.json
    python tools/build_web_catalog.py --check  # exit 1 if it is out of date (CI)
    python tools/build_web_catalog.py --stage web/models  # copy fetched bundled models for serving

Where the browser gets each ONNX file, in order of preference:

1. ``url``: the artifact URL from model.yaml, when its host answers
   cross-origin fetch() (Hugging Face, raw.githubusercontent.com).
2. ``site_path``: models listed in BUNDLE are fetched / exported by the
   GitHub Pages workflow (.github/workflows/pages.yml) with
   tools/fetch_model.py and served next to the page — GitHub release assets
   have no CORS headers, and exported models have no upstream URL at all.
3. A file from disk: run tools/fetch_model.py and pick
   ``<task>/<model>/weights/<file>.onnx`` in the page (always possible).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.mlmc import REPO_ROOT  # noqa: E402
from tools.mlmc.catalog import all_models  # noqa: E402
from tools.mlmc.detection import COCO80  # noqa: E402
from tools.mlmc.licenses import category  # noqa: E402
from tools.mlmc.pose import COCO17, SKELETON  # noqa: E402
from tools.mlmc.wholebody import PARTS as WB_PARTS, SKELETON as WB_SKELETON  # noqa: E402

OUT = REPO_ROOT / "web" / "catalog.json"
CLASSNAMES_SRC = REPO_ROOT / "tools" / "mlmc" / "data" / "imagenet_classnames.txt"
CLASSNAMES_OUT = REPO_ROOT / "web" / "data" / "imagenet_classnames.txt"
ADE150 = REPO_ROOT / "tools" / "mlmc" / "data" / "ade20k_150.json"
# License texts that must travel with redistributed weights: copied to
# web/licenses/<model>.txt (linked from the model card) and, when the model is
# bundled, next to the served file (models/<model>/LICENSE.txt).
LICENSE_COPIES = {
    "segformer_b0_ade": REPO_ROOT / "tools" / "mlmc" / "data" / "licenses" / "NVIDIA-SCL-NC_SegFormer.txt",
}

# Hosts that answer cross-origin fetch() with Access-Control-Allow-Origin.
# (github.com release downloads do not.)
CORS_HOSTS = ("huggingface.co", "raw.githubusercontent.com")

# model name -> (JS runner in web/js/runners.js, settings not in model.yaml).
# Settings mirror the Python runner defaults; ``max_side`` caps the input of
# dynamic-shape graphs so that phones stay responsive (the Python tools run
# them at source resolution).
WEB_RUNNERS: dict[str, tuple[str, dict]] = {
    # image classification (timm-style transform; size / crop_pct from model.yaml)
    "mobilenetv4_conv_small": ("timm_classifier", {}),
    "mobilenetv4_conv_medium": ("timm_classifier", {}),
    "repvit_m1_1": ("timm_classifier", {}),
    # object detection
    "dfine_n": ("hf_detr", {"score_thr": 0.5}),
    "dfine_s": ("hf_detr", {"score_thr": 0.5}),
    "rtdetr_r18vd": ("hf_detr", {"score_thr": 0.5}),
    "yolox_s": ("yolox", {"score_thr": 0.35, "iou_thr": 0.45}),
    "yolo26n": ("yolo_e2e", {"score_thr": 0.35}),
    # face detection
    "yunet_n": ("yunet", {"score_thr": 0.6, "nms_iou": 0.3, "max_side": 1280}),
    # pose estimation
    "yolo26n_pose": ("yolo_e2e_pose", {"score_thr": 0.3}),
    # depth estimation
    "depth_anything_v2_small": ("hf_depth", {}),
    "moge2_vits": ("moge2", {"num_tokens": 1800, "max_side": 512}),
    # background removal
    "rvm_mobilenetv3": ("rvm", {"max_side": 1280}),
    # OCR (detector + recognizer + dictionary; settings from model.yaml ``ocr:``)
    "ppocrv5_mobile_en": ("ppocr", {"max_side": 1920}),
    "ppocrv6_small": ("ppocr", {"max_side": 1920}),
    "ppocrv6_tiny": ("ppocr", {"max_side": 1920}),
    # promptable segmentation: the page prompts with the user's taps (points), not
    # with the Python runner's default detector boxes; ``summary`` replaces model.yaml's
    "edgetam": ("sam2", {"summary": "Meta EdgeTAM: on-device SAM 2 variant. Tap an object to cut it out; tap again to add, or exclude (right-click / − mode), parts."}),
    "sam21_hiera_tiny": ("sam2", {"summary": "Meta SAM 2.1 (Hiera-Tiny, 38.9M). Tap an object to cut it out; more accurate than EdgeTAM, about 5× slower to encode an image."}),
    # super-resolution: the frame is downscaled to a long side of lr_max_side (the
    # Python deployment setting: 1280x720 -> 320x180), then upscaled x4
    "realesr_general_x4v3": ("super_res", {"lr_max_side": 320}),
    "safmn_x4": ("super_res", {"lr_max_side": 320, "pad_multiple": 8}),
    "real_esrgan_x4plus": ("super_res", {"lr_max_side": 320, "summary": "Real-ESRGAN x4plus (2021): RRDBNet with a GAN loss (16.7M params). Sharpest of the three, but slow in the browser: about 18 s per image on 4-thread WebAssembly."}),
    # semantic segmentation (``task`` keeps it apart from tap-to-cut-out)
    "segformer_b0_ade": ("hf_semantic", {"task": "semantic_segmentation", "labels": "ade150", "max_side": 1280}),
    # whole-body pose: person boxes from D-FINE-N (``detector``, loaded with it)
    "dwpose_s": ("rtmpose", {"score_thr": 0.3, "max_people": 20, "split_ratio": 2.0, "detector": "dfine_n"}),
    "dwpose_m": ("rtmpose", {"score_thr": 0.3, "max_people": 20, "split_ratio": 2.0, "detector": "dfine_n"}),
    # Not listed: Mask2Former-Swin-T (184 MB, over the bundle limit), RTMW-l (whole-body,
    # 384x288; DWPose covers the task). BiRefNet-lite (1024 px Swin graph, > 10 min per image on 4-thread
    # WebAssembly) and BEN2-Base (float16 graph, no WebAssembly kernels; untested on WebGPU).
}


# Models the Pages workflow fetches with tools/fetch_model.py and serves at
# models/<name>/<file>. Kept to files < 100 MB whose fetch needs only
# torch / transformers / timm, plus a checkout of upstream code at a pinned
# commit (the super-resolution architectures) — no AGPL exporter.
BUNDLE = ("yolox_s", "dfine_n", "dfine_s", "rtdetr_r18vd", "yolo26n_pose",
          "depth_anything_v2_small", "repvit_m1_1", "rvm_mobilenetv3",
          "realesr_general_x4v3", "safmn_x4", "real_esrgan_x4plus", "segformer_b0_ade",
          "dwpose_s", "dwpose_m")


def browser_url(url: str | None) -> str | None:
    if not url:
        return None
    return url if urlparse(url).hostname in CORS_HOSTS else None


def entry(m) -> dict:
    runner, settings = WEB_RUNNERS[m.name]
    settings = dict(settings)
    summary = settings.pop("summary", m.meta.get("summary", ""))
    task = settings.pop("task", m.task)
    art = m.meta["artifacts"]["onnx"]
    lic = m.meta.get("license", {})
    w = lic.get("weights", {}).get("spdx")
    c = lic.get("code", {}).get("spdx")
    url = browser_url(art.get("url")) if art.get("fetch") == "download" else None
    extra = None
    if art.get("fetch") == "download_files":
        # several files (OCR: detector, recognizer, dictionary); usable only if every host allows CORS
        files = art["files"]
        if all(browser_url(f["url"]) for f in files):
            main = next(f for f in files if f["path"] == art["file"])
            url = main["url"]
            art = {**art, "sha256": main["sha256"]}
            extra = [{"name": f["path"], "url": f["url"], "sha256": f["sha256"]} for f in files if f is not main]
    e = {
        "name": m.name,
        "display_name": m.display_name,
        "task": task,
        "summary": summary,
        "runner": runner,
        "settings": settings,
        "input_shape": art["input_shape"],
        "file": art["file"],
        "url": url,
        "sha256": art.get("sha256") if url else None,
        "site_path": f"models/{m.name}/{art['file']}" if m.name in BUNDLE and not url else None,
        "fetch": art.get("fetch"),
        "license": {"code": c, "weights": w, "weights_category": category(w)},
        "source": m.meta.get("source", {}).get("repository"),
        "page": f"{m.task}/{m.name}",
    }
    if "classification" in m.meta:
        e["settings"] = {**m.meta["classification"], **settings}
    if "ocr" in m.meta:
        e["settings"] = {**m.meta["ocr"], **settings}
    if extra:
        e["extra_files"] = extra
    if settings.get("detector"):
        e["requires"] = [settings["detector"]]
    if m.name in LICENSE_COPIES:
        e["license_file"] = f"licenses/{m.name}.txt"
    return e


def build() -> dict[Path, str]:
    models = {m.name: m for m in all_models()}
    missing = sorted((set(WEB_RUNNERS) | set(BUNDLE)) - set(models))
    if missing:
        raise SystemExit(f"WEB_RUNNERS names unknown models: {missing}")
    entries = [entry(m) for m in all_models() if m.name in WEB_RUNNERS]
    catalog = {
        "_generated_by": "tools/build_web_catalog.py (do not edit by hand)",
        "labels": {"coco80": list(COCO80), "coco17": list(COCO17),
                   "coco17_skeleton": [list(p) for p in SKELETON],
                   "ade150": json.loads(ADE150.read_text(encoding="utf-8")),
                   "wholebody_skeleton": [list(p) for p in WB_SKELETON],
                   "wholebody_parts": WB_PARTS},
        "models": entries,
    }
    files = {
        OUT: json.dumps(catalog, indent=1, ensure_ascii=False) + "\n",
        CLASSNAMES_OUT: CLASSNAMES_SRC.read_text(encoding="utf-8"),
    }
    for name, src in LICENSE_COPIES.items():
        files[REPO_ROOT / "web" / "licenses" / f"{name}.txt"] = src.read_text(encoding="utf-8")
    return files


def bundled() -> list[str]:
    """Names the Pages workflow has to fetch (BUNDLE minus CORS-reachable ones)."""
    return [e["name"] for e in json.loads(build()[OUT])["models"] if e["site_path"]]


def stage(dest: Path, only=None) -> None:
    """Copy the bundled models' fetched artifacts to ``dest/<name>/<file>``.

    float64 parts of a graph are moved to float32 on the way
    (tools/mlmc/export.py ``patch_for_web``), because ONNX Runtime Web has no
    float64 kernels; ``dest/<name>/provenance.json`` records the source file's
    SHA-256 and every change.
    """
    from tools.fetch_model import sha256
    from tools.mlmc.catalog import get_model
    from tools.mlmc.export import patch_for_web

    for name in bundled():
        if only and name not in only:
            continue
        m = get_model(name)
        src = m.artifact_path("onnx")
        if not src.exists():
            raise SystemExit(f"{name}: {src.relative_to(REPO_ROOT)} missing; run tools/fetch_model.py {name}")
        dst = dest / name / src.name
        changes = patch_for_web(src, dst)
        if not changes:
            shutil.copyfile(src, dst)  # keep the exact bytes
        record = {
            "model": name,
            "source_file": str(src.relative_to(REPO_ROOT)).replace("\\", "/"),
            "source_sha256": sha256(src),
            "served_sha256": sha256(dst),
            "web_changes": changes,
            "staged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        upstream = src.parent / "provenance.json"
        if upstream.exists():
            record["source_provenance"] = json.loads(upstream.read_text(encoding="utf-8"))
        if name in LICENSE_COPIES:
            shutil.copyfile(LICENSE_COPIES[name], dst.parent / "LICENSE.txt")
        (dst.parent / "provenance.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(f"[{name}] -> {dst} ({len(changes)} float64 -> float32 changes)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list-bundled", action="store_true",
                    help="print the model names the Pages workflow fetches, then exit")
    ap.add_argument("--stage", type=Path, metavar="DIR",
                    help="copy the bundled models' fetched ONNX files into DIR, then exit")
    ap.add_argument("--only", nargs="+", metavar="MODEL",
                    help="with --stage: only these bundled models (e.g. the browser tests' subset)")
    args = ap.parse_args()
    if args.stage:
        stage(args.stage, only=set(args.only) if args.only else None)
        return
    if args.list_bundled:
        print(" ".join(bundled()))
        return
    stale = []
    for path, text in build().items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            stale.append(path)
            if not args.check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
    if args.check and stale:
        print("out of date:", *[p.relative_to(REPO_ROOT) for p in stale])
        sys.exit(1)
    print("updated:" if stale else "up to date", *[p.relative_to(REPO_ROOT) for p in stale])


if __name__ == "__main__":
    main()
