import numpy as np
import pytest
import supervision as sv
from pydantic import ValidationError

from workflow.postprocess import (
    apply_confidence_gate,
    apply_nms,
    filter_classes,
    postprocess,
    to_records,
)
from workflow.runner import MockModel
from workflow.schemas import DetectionManifest, ModelMeta, PixelBBox, PostprocessConfig, TileMeta


def make_dets(boxes, confs, names):
    lookup = {"car": 0, "truck": 1, "boat": 2}
    det = sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        confidence=np.array(confs, dtype=np.float32),
        class_id=np.array([lookup[n] for n in names]),
    )
    det.data["class_name"] = np.array(names)
    return det


@pytest.fixture
def overlapping():
    # two near-identical cars, one truck overlapping the first car, one isolated boat
    return make_dets(
        boxes=[[10, 10, 50, 50], [12, 11, 51, 52], [11, 10, 50, 49], [200, 200, 240, 240]],
        confs=[0.90, 0.70, 0.80, 0.60],
        names=["car", "car", "truck", "boat"],
    )


# --- confidence gate -------------------------------------------------------------


def test_default_threshold_drops_low_scores():
    det = make_dets([[0, 0, 10, 10], [20, 20, 30, 30]], [0.3, 0.6], ["car", "car"])
    out = apply_confidence_gate(det, default_threshold=0.5)
    assert out.confidence.tolist() == pytest.approx([0.6])


def test_per_class_threshold_overrides_default():
    det = make_dets(
        [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
        [0.45, 0.45, 0.45],
        ["car", "truck", "boat"],
    )
    out = apply_confidence_gate(det, default_threshold=0.5, class_thresholds={"boat": 0.4})
    assert list(out.data["class_name"]) == ["boat"]


def test_threshold_is_inclusive():
    det = make_dets([[0, 0, 10, 10]], [0.5], ["car"])
    assert len(apply_confidence_gate(det, 0.5)) == 1


def test_gate_falls_back_to_class_id_without_names():
    det = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=np.float32),
        confidence=np.array([0.3, 0.3], dtype=np.float32),
        class_id=np.array([0, 1]),
    )
    out = apply_confidence_gate(det, 0.5, class_thresholds={"1": 0.2})
    assert out.class_id.tolist() == [1]


def test_gate_on_empty_detections():
    assert len(apply_confidence_gate(sv.Detections.empty(), 0.5)) == 0


# --- class filter -----------------------------------------------------------------


def test_filter_classes(overlapping):
    out = filter_classes(overlapping, ["boat", "truck"])
    assert sorted(out.data["class_name"]) == ["boat", "truck"]


def test_empty_allow_list_keeps_all(overlapping):
    assert len(filter_classes(overlapping, [])) == len(overlapping)


# --- NMS --------------------------------------------------------------------------


def test_class_aware_nms_keeps_overlapping_different_classes(overlapping):
    out = apply_nms(overlapping, iou_threshold=0.5, class_agnostic=False)
    # duplicate car removed, truck survives despite overlap with the car
    assert sorted(out.data["class_name"]) == ["boat", "car", "truck"]
    car_conf = out.confidence[out.data["class_name"] == "car"]
    assert car_conf.tolist() == pytest.approx([0.9])


def test_class_agnostic_nms_suppresses_across_classes(overlapping):
    out = apply_nms(overlapping, iou_threshold=0.5, class_agnostic=True)
    assert sorted(out.data["class_name"]) == ["boat", "car"]


def test_nms_keeps_low_iou_boxes():
    det = make_dets([[0, 0, 10, 10], [8, 8, 18, 18]], [0.9, 0.8], ["car", "car"])
    assert len(apply_nms(det, iou_threshold=0.5)) == 2


# --- full chain + serialisation -----------------------------------------------------


def test_postprocess_chain(overlapping):
    cfg = PostprocessConfig(
        confidence_threshold=0.75,
        class_thresholds={"boat": 0.5},
        nms={"iou_threshold": 0.5, "class_agnostic": True},
    )
    out = postprocess(overlapping, cfg)
    # 0.70 car gated out; truck (0.80) suppressed by car (0.90) agnostically; boat kept by override
    assert sorted(out.data["class_name"]) == ["boat", "car"]


def test_min_threshold_covers_overrides():
    cfg = PostprocessConfig(confidence_threshold=0.4, class_thresholds={"boat": 0.25})
    assert cfg.min_threshold == 0.25


def test_to_records_normalises_and_clips():
    det = make_dets([[-5, 10, 50, 120]], [0.876543], ["car"])
    (rec,) = to_records(det, width=100, height=100)
    assert rec.bbox_px.x_min == 0 and rec.bbox_px.y_max == 100
    assert rec.bbox_norm.x_max == pytest.approx(0.5)
    assert rec.confidence == pytest.approx(0.8765)


def test_to_records_drops_boxes_outside_tile():
    det = make_dets([[120, 120, 150, 150]], [0.9], ["car"])
    assert to_records(det, width=100, height=100) == []


def test_manifest_round_trip():
    det = make_dets([[10, 10, 50, 50]], [0.9], ["car"])
    manifest = DetectionManifest(
        device="cpu",
        tile=TileMeta(tile_id="t1", source_path="t1.jpg", width=100, height=100),
        model=ModelMeta(model_id="m", model_version="1", backend="mock"),
        detections=to_records(det, 100, 100),
    )
    again = DetectionManifest.model_validate_json(manifest.model_dump_json())
    assert again == manifest and again.count == 1


def test_bbox_schema_rejects_inverted_box():
    with pytest.raises(ValidationError):
        PixelBBox(x_min=10, y_min=10, x_max=5, y_max=20)


def test_invalid_class_threshold_rejected():
    with pytest.raises(ValidationError):
        PostprocessConfig(class_thresholds={"car": 1.5})


def test_mock_model_output_dedupes_under_nms():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    raw = MockModel().predict(image, confidence=0.0)
    out = apply_nms(raw, iou_threshold=0.5)
    assert len(out) < len(raw)
