"""Evaluate the exported .tflite models rather than the in-memory model.

Why this is separate: `model.evaluate()` in Model Maker scores the Keras graph. The artifact
that ships to the phone is the converted .tflite. If the Keras QAT model scores fine and the
exported int8 model does not, the failure is in conversion, not in training.

Inference goes through the MediaPipe Tasks ObjectDetector rather than a raw TFLite
interpreter, because Model Maker exports task-format models with metadata and reproducing
the anchor decoding by hand would add another possible source of error.

Note on the ground truth: Model Maker's `labels.json` is COCO-shaped but not COCO-valid.
Annotations carry no `id`, `area` or `iscrowd`, and the category list includes a synthetic
`background` class at index 0. pycocotools rejects the first and would score the second as
a real class. Both are fixed in `normalize_coco` below rather than by hand-editing data.

Usage:
    # run the exported models (needs mediapipe and the .tflite files from the notebook)
    python src/eval_tflite.py --run-dir results/colab/MOBILENET_MULTI_AVG \
                              --val-dir data/android_figurine/validation

    # or recompute every metric from the detections saved in this repository
    python src/eval_tflite.py --rescore --run-dir results/colab/MOBILENET_MULTI_AVG \
                              --val-dir data/android_figurine/validation
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from metrics import summarize

BACKGROUND_NAMES = {"background", "__background__", "background_class"}


def normalize_coco(labels_json: Path, drop_background: bool = True) -> tuple[Path, dict]:
    """Make Model Maker's labels.json valid for pycocotools.

    Adds the fields COCO requires but Model Maker omits, and removes the synthetic
    background category so it is not scored as an object class. Returns the path to a
    temporary normalized file plus the name -> id map for the surviving categories.
    """
    coco = json.loads(labels_json.read_text())

    categories = coco["categories"]
    dropped_ids: set[int] = set()
    if drop_background:
        keep = []
        for cat in categories:
            if cat["name"].strip().lower() in BACKGROUND_NAMES:
                dropped_ids.add(cat["id"])
            else:
                keep.append(cat)
        categories = keep

    annotations = []
    for i, ann in enumerate(coco["annotations"], start=1):
        if ann["category_id"] in dropped_ids:
            continue
        x, y, w, h = ann["bbox"]
        annotations.append({
            "id": ann.get("id", i),
            "image_id": ann["image_id"],
            "category_id": ann["category_id"],
            "bbox": [float(x), float(y), float(w), float(h)],
            "area": ann.get("area", float(w) * float(h)),
            "iscrowd": ann.get("iscrowd", 0),
        })

    normalized = {
        "images": coco["images"],
        "annotations": annotations,
        "categories": categories,
    }
    tmp = Path(tempfile.mkstemp(suffix="_gt.json")[1])
    tmp.write_text(json.dumps(normalized))

    name_to_id = {c["name"]: c["id"] for c in categories}
    print(f"  ground truth: {len(normalized['images'])} images, "
          f"{len(annotations)} annotations, classes {list(name_to_id)}"
          + (f", dropped background id {sorted(dropped_ids)}" if dropped_ids else ""))
    return tmp, name_to_id


def build_detector(model_path: Path, score_threshold: float, max_results: int):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        score_threshold=score_threshold,
        max_results=max_results,
    )
    return vision.ObjectDetector.create_from_options(options), mp


def run_model(model_path: Path, val_dir: Path, name_to_id: dict[str, int],
              score_threshold: float, max_results: int) -> list[dict]:
    coco = json.loads((val_dir / "labels.json").read_text())
    images = {img["file_name"]: img["id"] for img in coco["images"]}

    detector, mp = build_detector(model_path, score_threshold, max_results)
    detections: list[dict] = []
    unmapped: set[str] = set()

    for file_name, image_id in images.items():
        path = val_dir / "images" / file_name
        if not path.exists():
            continue
        mp_image = mp.Image.create_from_file(str(path))
        result = detector.detect(mp_image)
        for det in result.detections:
            box = det.bounding_box
            category = det.categories[0]
            label = category.category_name
            if label not in name_to_id:
                unmapped.add(label)
                continue
            detections.append({
                "image_id": int(image_id),
                "category_id": int(name_to_id[label]),
                "bbox": [float(box.origin_x), float(box.origin_y),
                         float(box.width), float(box.height)],
                "score": float(category.score),
            })

    if unmapped:
        print(f"  note: predicted labels not in the category list, dropped: {sorted(unmapped)}")
    detector.close()
    return detections


def rescore(args) -> int:
    """Recompute the metrics from saved detections and compare them with eval_summary.json."""
    gt_json, _ = normalize_coco(args.val_dir / "labels.json",
                                drop_background=not args.keep_background)
    saved = json.loads((args.run_dir / "eval_summary.json").read_text())
    mismatches = 0
    rows = []
    for variant, expected in sorted(saved.items()):
        dt_json = args.run_dir / "eval" / f"{variant}_detections.json"
        result = summarize(gt_json, dt_json, args.iou)
        pairs = [(result["coco"][k], expected["coco"][k]) for k in ("AP", "AP50", "AP75")]
        pairs.append((result["f1_correct"], expected["f1_correct"]))
        ok = all(abs(a - b) < 1e-9 for a, b in pairs)
        mismatches += not ok
        rows.append((variant, [a for a, _ in pairs], expected["model_size_mb"], ok))

    print(f"\n{'variant':<22}{'AP':>8}{'AP50':>8}{'AP75':>8}{'F1':>8}{'MB':>8}  matches saved")
    for variant, values, size_mb, ok in rows:
        print(f"{variant:<22}" + "".join(f"{v:>8.4f}" for v in values)
              + f"{size_mb:>8.2f}  {'yes' if ok else 'NO'}")
    return 1 if mismatches else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--score-threshold", type=float, default=0.001,
                    help="keep low; the F1 threshold is swept afterwards")
    ap.add_argument("--max-results", type=int, default=100)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--keep-background", action="store_true",
                    help="score the synthetic background class too (normally wrong)")
    ap.add_argument("--rescore", action="store_true",
                    help="score the saved eval/*_detections.json, without running any model")
    args = ap.parse_args()

    if args.rescore:
        return rescore(args)

    export_dir = args.run_dir / "exported"
    models = sorted(export_dir.glob("*.tflite"))
    if not models:
        raise SystemExit(f"no .tflite files in {export_dir}")

    gt_json, name_to_id = normalize_coco(args.val_dir / "labels.json",
                                         drop_background=not args.keep_background)
    eval_dir = args.run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    table: dict[str, dict] = {}
    for model_path in models:
        variant = model_path.stem
        size_mb = model_path.stat().st_size / 1e6
        print(f"\n=== {variant} ({size_mb:.2f} MB) ===")
        try:
            detections = run_model(model_path, args.val_dir, name_to_id,
                                   args.score_threshold, args.max_results)
            print(f"  {len(detections)} detections")
            dt_json = eval_dir / f"{variant}_detections.json"
            dt_json.write_text(json.dumps(detections))
            if not detections:
                table[variant] = {"error": "no detections", "model_size_mb": size_mb}
                continue
            result = summarize(gt_json, dt_json, args.iou)
            curve = result.pop("_curve", None)
            if curve:
                (eval_dir / f"{variant}_pr_curve.json").write_text(json.dumps(curve))
            result["model_size_mb"] = size_mb
            result["n_detections"] = len(detections)
            table[variant] = result
        except Exception as exc:  # noqa: BLE001
            import traceback
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            table[variant] = {"error": f"{type(exc).__name__}: {exc}",
                              "model_size_mb": size_mb}

    out = args.run_dir / "eval_summary.json"
    out.write_text(json.dumps(table, indent=2))
    print(f"\nwrote {out}\n")

    header = f"{'variant':<28}{'AP':>8}{'AP50':>8}{'AP75':>8}{'F1':>8}{'F1(AP/AR)':>12}{'MB':>8}"
    print(header)
    print("-" * len(header))
    for variant, result in table.items():
        if "error" in result:
            print(f"{variant:<28}{'ERROR':>8}{'':>28}{result['model_size_mb']:>8.2f}")
            continue
        coco = result.get("coco", {})
        print(f"{variant:<28}"
              f"{coco.get('AP', float('nan')):>8.4f}"
              f"{coco.get('AP50', float('nan')):>8.4f}"
              f"{coco.get('AP75', float('nan')):>8.4f}"
              f"{result.get('f1_correct', float('nan')):>8.4f}"
              f"{result.get('f1_from_ap_ar_CONTRAST_ONLY', float('nan')):>12.4f}"
              f"{result['model_size_mb']:>8.2f}")
    print("\nF1 is at the best score threshold; F1(AP/AR) is the comparison formula, "
          "see metrics.py.")

    for variant, result in table.items():
        per_class = result.get("coco", {}).get("per_class_AP")
        if per_class:
            print(f"\nper-class AP, {variant}:")
            for name, value in per_class.items():
                print(f"  {name:<20}{value:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
