"""Annotated diagnostic previews via supervision annotators."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from workflow.postprocess import class_names_of


def annotate(image: np.ndarray, detections: sv.Detections) -> np.ndarray:
    canvas = image.copy()
    if len(detections) == 0:
        return canvas
    labels = [
        f"{name} {conf:.2f}" for name, conf in zip(class_names_of(detections), detections.confidence)
    ]
    canvas = sv.BoxAnnotator(thickness=2).annotate(scene=canvas, detections=detections)
    return sv.LabelAnnotator(text_scale=0.4, text_padding=3).annotate(
        scene=canvas, detections=detections, labels=labels
    )


def save_preview(image: np.ndarray, detections: sv.Detections, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), annotate(image, detections)):
        raise OSError(f"failed to write preview: {path}")
    return path
