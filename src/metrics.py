"""COCO metrics, precision-recall curves and F1 at the best operating point.

F1 is computed two ways, so that results can be compared with published ones:

* `best_f1`: precision and recall as a function of the confidence threshold, and F1 at the
  threshold that maximizes it. This is the number to quote.
* `f1_from_ap_ar`: 2PR/(P+R) with P = AP@[.50:.95] and R = AR@[.50:.95]. AP and AR are
  averages over ten IoU thresholds, so this is a different quantity, kept as a labelled
  comparison row because it is used in the literature.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- COCO


def coco_evaluate(gt_json: Path, dt_json: Path) -> dict:
    """Standard COCO metrics, including per-class AP."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(gt_json))
    if not json.loads(Path(dt_json).read_text()):
        return {"error": "no detections"}
    coco_dt = coco_gt.loadRes(str(dt_json))

    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl",
            "ARmax1", "ARmax10", "ARmax100", "ARs", "ARm", "ARl"]
    overall = {k: float(v) for k, v in zip(keys, ev.stats)}

    per_class = {}
    for idx, cat_id in enumerate(ev.params.catIds):
        # precision has shape [T, R, K, A, M]
        precision = ev.eval["precision"][:, :, idx, 0, 2]
        valid = precision[precision > -1]
        name = coco_gt.loadCats([cat_id])[0]["name"]
        per_class[name] = float(np.mean(valid)) if valid.size else float("nan")

    overall["per_class_AP"] = per_class
    return overall


# ------------------------------------------------------------------- PR and F1


def _iou(box_a, box_b) -> float:
    """boxes in COCO xywh."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    return inter / (aw * ah + bw * bh - inter)


def precision_recall_curve(gt_json: Path, dt_json: Path,
                           iou_threshold: float = 0.5) -> dict:
    """Greedy matching at a fixed IoU, detections sorted by score.

    Returns arrays of precision, recall and F1 indexed by score threshold, so you can
    report F1 at the operating point that actually maximizes it — which is what an F1
    number is supposed to mean.
    """
    gt = json.loads(Path(gt_json).read_text())
    dets = json.loads(Path(dt_json).read_text())

    gt_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in gt["annotations"]:
        if ann.get("iscrowd"):
            continue
        gt_by_image[ann["image_id"]].append({"bbox": ann["bbox"],
                                             "cat": ann["category_id"],
                                             "used": False})
    n_gt = sum(len(v) for v in gt_by_image.values())
    if n_gt == 0:
        return {"error": "no ground truth"}
    if not dets:
        return {"error": "no detections", "n_gt": n_gt}

    dets = sorted(dets, key=lambda d: -d["score"])
    tp = np.zeros(len(dets))
    fp = np.zeros(len(dets))

    for i, det in enumerate(dets):
        candidates = [g for g in gt_by_image.get(det["image_id"], [])
                      if g["cat"] == det["category_id"] and not g["used"]]
        if not candidates:
            fp[i] = 1
            continue
        ious = [_iou(det["bbox"], g["bbox"]) for g in candidates]
        best = int(np.argmax(ious))
        if ious[best] >= iou_threshold:
            candidates[best]["used"] = True
            tp[i] = 1
        else:
            fp[i] = 1

    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    recall = cum_tp / n_gt
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    best_idx = int(np.argmax(f1))
    return {
        "iou_threshold": iou_threshold,
        "n_gt": int(n_gt),
        "n_det": len(dets),
        "best_f1": float(f1[best_idx]),
        "best_f1_precision": float(precision[best_idx]),
        "best_f1_recall": float(recall[best_idx]),
        "best_f1_score_threshold": float(dets[best_idx]["score"]),
        "curve": {
            "score": [float(d["score"]) for d in dets],
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
        },
    }


def f1_from_ap_ar(ap: float, ar: float) -> float:
    """F1 formula applied to AP and AR. A comparison row, not an operating-point F1."""
    if ap is None or ar is None or (ap + ar) == 0:
        return float("nan")
    return 2 * ap * ar / (ap + ar)


def summarize(gt_json: Path, dt_json: Path, iou_threshold: float = 0.5) -> dict:
    coco = coco_evaluate(gt_json, dt_json)
    pr = precision_recall_curve(gt_json, dt_json, iou_threshold)
    out = {"coco": coco, "pr": {k: v for k, v in pr.items() if k != "curve"}}
    if "AP" in coco:
        out["f1_correct"] = pr.get("best_f1")
        out["f1_from_ap_ar_CONTRAST_ONLY"] = f1_from_ap_ar(
            coco.get("AP"), coco.get("ARmax100")
        )
    out["_curve"] = pr.get("curve")
    return out
