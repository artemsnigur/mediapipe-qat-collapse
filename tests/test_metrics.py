import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval_tflite import normalize_coco  # noqa: E402
from metrics import _iou, f1_from_ap_ar, precision_recall_curve, summarize  # noqa: E402


def write(path, data):
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def ground_truth(tmp_path):
    """Two images, one object each, already valid COCO."""
    return write(tmp_path / "gt.json", {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 200},
                   {"id": 2, "file_name": "b.jpg", "width": 200, "height": 200}],
        "categories": [{"id": 1, "name": "android"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 100, 100],
             "area": 10000, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [50, 50, 100, 100],
             "area": 10000, "iscrowd": 0},
        ],
    })


def detection(image_id, bbox, score, category_id=1):
    return {"image_id": image_id, "category_id": category_id, "bbox": bbox, "score": score}


def test_iou():
    assert _iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert _iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3)
    assert _iou([0, 0, 10, 10], [20, 20, 10, 10]) == 0.0


def test_perfect_detections_score_one(tmp_path, ground_truth):
    dets = write(tmp_path / "dt.json", [detection(1, [10, 10, 100, 100], 0.9),
                                        detection(2, [50, 50, 100, 100], 0.8)])
    result = summarize(ground_truth, dets)
    assert result["coco"]["AP"] == pytest.approx(1.0)
    assert result["f1_correct"] == pytest.approx(1.0)


def test_best_f1_ignores_low_score_false_positives(tmp_path, ground_truth):
    dets = write(tmp_path / "dt.json", [detection(1, [10, 10, 100, 100], 0.9),
                                        detection(2, [50, 50, 100, 100], 0.8),
                                        detection(1, [150, 150, 20, 20], 0.1)])
    curve = precision_recall_curve(ground_truth, dets)
    assert curve["best_f1"] == pytest.approx(1.0)
    assert curve["best_f1_score_threshold"] == pytest.approx(0.8)


def test_second_box_on_the_same_object_is_a_false_positive(tmp_path, ground_truth):
    dets = write(tmp_path / "dt.json", [detection(1, [10, 10, 100, 100], 0.9),
                                        detection(1, [12, 12, 100, 100], 0.85)])
    curve = precision_recall_curve(ground_truth, dets)
    assert curve["curve"]["precision"] == pytest.approx([1.0, 0.5])
    assert curve["curve"]["recall"] == pytest.approx([0.5, 0.5])


def test_wrong_class_does_not_match(tmp_path, ground_truth):
    dets = write(tmp_path / "dt.json", [detection(1, [10, 10, 100, 100], 0.9, category_id=2)])
    assert precision_recall_curve(ground_truth, dets)["best_f1"] == 0.0


def test_no_detections_is_reported_not_raised(tmp_path, ground_truth):
    dets = write(tmp_path / "dt.json", [])
    assert summarize(ground_truth, dets)["coco"] == {"error": "no detections"}


def test_f1_from_ap_ar():
    assert f1_from_ap_ar(0.5, 0.5) == pytest.approx(0.5)
    assert f1_from_ap_ar(0.0, 0.0) != f1_from_ap_ar(0.0, 0.0)  # NaN


def test_normalize_adds_fields_and_drops_background(tmp_path):
    labels = write(tmp_path / "labels.json", {
        "images": [{"id": 1, "file_name": "a.jpg"}],
        "categories": [{"id": 0, "name": "background"}, {"id": 1, "name": "android"}],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": [1, 2, 3, 4]},
                        {"image_id": 1, "category_id": 0, "bbox": [0, 0, 9, 9]}],
    })
    path, name_to_id = normalize_coco(labels)
    coco = json.loads(path.read_text())
    assert name_to_id == {"android": 1}
    assert coco["annotations"] == [{"id": 1, "image_id": 1, "category_id": 1,
                                    "bbox": [1.0, 2.0, 3.0, 4.0], "area": 12.0, "iscrowd": 0}]
