"""Pure NumPy / supervision post-processing: confidence gating, class filtering, NMS, serialisation.

Nothing here touches a model or the network, so it is fully unit-testable on CPU.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import supervision as sv

from workflow.schemas import Detection, NormalizedBBox, PixelBBox, PostprocessConfig

CLASS_NAME_KEY = "class_name"


def class_names_of(detections: sv.Detections) -> np.ndarray:
    """Return a class-name per detection, falling back to the stringified class_id."""
    names = detections.data.get(CLASS_NAME_KEY)
    if names is not None and len(names) == len(detections):
        return np.asarray(names, dtype=object)
    ids = detections.class_id if detections.class_id is not None else np.full(len(detections), -1)
    return np.asarray([str(i) for i in ids], dtype=object)


def apply_confidence_gate(
    detections: sv.Detections,
    default_threshold: float,
    class_thresholds: Mapping[str, float] | None = None,
) -> sv.Detections:
    """Keep detections whose confidence >= their class threshold (or the default)."""
    if len(detections) == 0:
        return detections
    if detections.confidence is None:
        raise ValueError("detections have no confidence scores")
    class_thresholds = class_thresholds or {}
    names = class_names_of(detections)
    thresholds = np.array([class_thresholds.get(n, default_threshold) for n in names], dtype=float)
    return detections[detections.confidence >= thresholds]


def filter_classes(detections: sv.Detections, allowed: Sequence[str]) -> sv.Detections:
    """Keep only detections whose class name is in `allowed`. Empty `allowed` keeps everything."""
    if not allowed or len(detections) == 0:
        return detections
    mask = np.isin(class_names_of(detections), list(allowed))
    return detections[mask]


def apply_nms(
    detections: sv.Detections, iou_threshold: float, class_agnostic: bool = False
) -> sv.Detections:
    """Remove duplicate overlapping boxes (e.g. the same roof found on two tile edges)."""
    if len(detections) <= 1:
        return detections
    return detections.with_nms(threshold=iou_threshold, class_agnostic=class_agnostic)


def postprocess(detections: sv.Detections, cfg: PostprocessConfig) -> sv.Detections:
    """Full chain: class filter -> confidence gate -> NMS."""
    detections = filter_classes(detections, cfg.allowed_classes)
    detections = apply_confidence_gate(detections, cfg.confidence_threshold, cfg.class_thresholds)
    return apply_nms(detections, cfg.nms.iou_threshold, cfg.nms.class_agnostic)


def to_records(detections: sv.Detections, width: int, height: int) -> list[Detection]:
    """Serialise supervision detections into schema-validated records (pixel + normalised boxes)."""
    if len(detections) == 0:
        return []
    names = class_names_of(detections)
    ids = detections.class_id if detections.class_id is not None else np.full(len(detections), -1)
    xyxy = detections.xyxy.astype(float).copy()
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)

    records: list[Detection] = []
    for (x1, y1, x2, y2), cid, name, conf in zip(xyxy, ids, names, detections.confidence):
        if x2 <= x1 or y2 <= y1:  # degenerate after clipping to the tile
            continue
        records.append(
            Detection(
                class_id=int(cid),
                class_name=str(name),
                confidence=round(float(conf), 4),
                bbox_px=PixelBBox(x_min=round(x1, 2), y_min=round(y1, 2), x_max=round(x2, 2), y_max=round(y2, 2)),
                bbox_norm=NormalizedBBox(
                    x_min=round(x1 / width, 6),
                    y_min=round(y1 / height, 6),
                    x_max=round(x2 / width, 6),
                    y_max=round(y2 / height, 6),
                ),
            )
        )
    return records
