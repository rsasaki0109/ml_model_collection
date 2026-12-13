"""SAM 2-family promptable segmentation (onnx-community ONNX exports).

Two graphs, as exported by onnx-community for transformers' Sam2 / EdgeTam:
    vision_encoder:  pixel_values [1,3,1024,1024] -> image_embeddings.0/.1/.2
    prompt_encoder_mask_decoder:
        input_points [1,1,N,2], input_labels [1,1,N], input_boxes [1,nb,4]
        (coordinates in the 1024x1024 input frame) + the three embeddings
        -> iou_scores [1,nb,3], pred_masks [1,nb,3,256,256], object_score_logits

Pre-processing follows ``Sam2ImageProcessor``: RGB, resize (no padding) to
1024x1024, ImageNet mean/std. For each prompt the mask with the highest
predicted IoU is kept (multimask output), bilinearly upsampled from 256x256
to the source size and thresholded at 0.

Prompts: by default boxes come from a detector in this collection
(``prompt_model``, e.g. D-FINE-N), so the model behaves as "detect, then
segment" and returns :class:`InstanceMasks` with the detector's labels and
scores. ``segment()`` takes user prompts instead: boxes (one object each) or
points with labels (1 = include, 0 = exclude; one object), in source pixels.
The in-browser demo (web/js/sam.js) is the point-prompt path.
"""

from __future__ import annotations

import cv2
import numpy as np

from tools.mlmc.detection import ort_session
from tools.mlmc.segmentation import InstanceMasks

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
S = 1024


class Segmenter:
    def __init__(self, model, provider="cuda", prompt_model="dfine_n", score_thr=0.5,
                 max_prompts=100):
        from tools.mlmc.catalog import get_model

        self.enc = ort_session(model.artifact_path("onnx"), provider)
        self.dec = ort_session(model.weights_dir / "prompt_encoder_mask_decoder.onnx", provider)
        self.sess = self.enc  # benchmark.py reads the execution provider from .sess
        self.detector = get_model(prompt_model).load_runner(provider=provider, score_thr=score_thr)
        self.max_prompts = max_prompts
        self.emb_names = [o.name for o in self.enc.get_outputs()]

    @staticmethod
    def pixels(frame_bgr):
        img = cv2.cvtColor(cv2.resize(frame_bgr, (S, S), interpolation=cv2.INTER_LINEAR),
                           cv2.COLOR_BGR2RGB)
        x = ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        return np.ascontiguousarray(x)

    def preprocess(self, frame_bgr):
        """Runs the prompt detector too (its time counts as pre-processing)."""
        h, w = frame_bgr.shape[:2]
        det = self.detector(frame_bgr)
        order = np.argsort(-det.scores)[: self.max_prompts]
        boxes = det.boxes[order] * np.array([S / w, S / h, S / w, S / h], np.float32)
        meta = (w, h, det.boxes[order], det.scores[order], [det.labels[i] for i in order])
        return (self.pixels(frame_bgr), boxes.astype(np.float32)), meta

    def decode(self, emb, boxes=None, points=None, labels=None):
        """Prompt-encoder + mask decoder on encoder outputs; prompts in the 1024 x 1024 frame."""
        feeds = {name: e for name, e in zip(self.emb_names, emb)}
        pts = np.zeros((1, 1, 0, 2), np.float32) if points is None else np.asarray(points, np.float32).reshape(1, 1, -1, 2)
        lab = np.zeros((1, 1, 0), np.int64) if labels is None else np.asarray(labels, np.int64).reshape(1, 1, -1)
        box = np.zeros((1, 0, 4), np.float32) if boxes is None else np.asarray(boxes, np.float32).reshape(1, -1, 4)
        feeds.update({"input_points": pts, "input_labels": lab, "input_boxes": box})
        return self.dec.run(["iou_scores", "pred_masks"], feeds)

    def infer(self, x):
        pixels, boxes = x
        emb = self.enc.run(None, {"pixel_values": pixels})
        return self.decode(emb, boxes=boxes) if len(boxes) else None

    @staticmethod
    def masks(out, w, h):
        """Best-IoU mask per prompt, upsampled to w x h and thresholded at 0; and its predicted IoU."""
        iou, pred = out[0][0], out[1][0]                     # (nb, 3), (nb, 3, 256, 256)
        best = iou.argmax(-1)
        masks = np.stack([cv2.resize(pred[i, best[i]], (w, h), interpolation=cv2.INTER_LINEAR) > 0
                          for i in range(len(best))])
        return masks, iou[np.arange(len(best)), best]

    def postprocess(self, out, meta):
        w, h, boxes, scores, labels = meta
        masks = np.zeros((len(boxes), h, w), bool) if out is None else self.masks(out, w, h)[0]
        return InstanceMasks(boxes.astype(np.float32), scores.astype(np.float32), labels, masks)

    def segment(self, frame_bgr, boxes=None, points=None, labels=None):
        """User prompts, in source pixels: ``boxes`` (n, 4) give one object each; ``points``
        (n, 2) with ``labels`` (1 include / 0 exclude) give one object. Scores are the
        decoder's predicted IoU."""
        h, w = frame_bgr.shape[:2]
        emb = self.enc.run(None, {"pixel_values": self.pixels(frame_bgr)})
        sx, sy = S / w, S / h
        if boxes is not None and len(boxes):
            boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
            out = self.decode(emb, boxes=boxes * np.array([sx, sy, sx, sy], np.float32))
            src = boxes
        elif points is not None and len(points):
            points = np.asarray(points, np.float32).reshape(-1, 2)
            labels = np.ones(len(points), np.int64) if labels is None else labels
            out = self.decode(emb, points=points * np.array([sx, sy], np.float32), labels=labels)
            m = points[np.asarray(labels) > 0] if np.any(np.asarray(labels) > 0) else points
            src = np.array([[m[:, 0].min(), m[:, 1].min(), m[:, 0].max(), m[:, 1].max()]], np.float32)
        else:
            return InstanceMasks(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), [],
                                 np.zeros((0, h, w), bool))
        masks, iou = self.masks(out, w, h)
        boxes_out = []
        for mk, b in zip(masks, src):
            ys, xs = np.nonzero(mk)
            boxes_out.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if len(xs) else list(b))
        return InstanceMasks(np.asarray(boxes_out, np.float32), iou.astype(np.float32),
                             ["object"] * len(masks), masks)

    def __call__(self, frame_bgr):
        x, meta = self.preprocess(frame_bgr)
        return self.postprocess(self.infer(x), meta)
