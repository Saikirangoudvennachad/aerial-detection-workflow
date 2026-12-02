"""Model execution, isolated from post-processing.

Every backend returns a plain `supervision.Detections` (xyxy, confidence, class_id, data["class_name"]).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import supervision as sv

from workflow.postprocess import CLASS_NAME_KEY


class DetectionModel(Protocol):
    def predict(self, image: np.ndarray, confidence: float) -> sv.Detections: ...


def resolve_device(requested: str = "auto") -> str:
    """Pick 'cuda' only when an ONNX Runtime CUDA provider (used by Roboflow inference) is present."""
    if requested == "cpu":
        return "cpu"
    try:
        import onnxruntime as ort

        cuda_ok = "CUDAExecutionProvider" in ort.get_available_providers()
    except ImportError:
        cuda_ok = False
    if requested == "cuda" and not cuda_ok:
        raise RuntimeError("device=cuda requested but CUDAExecutionProvider is not available")
    return "cuda" if cuda_ok else "cpu"


class RoboflowModel:
    """Local inference via the `inference` package (weights are pulled once, then cached)."""

    def __init__(self, model_id: str, api_key: str | None = None):
        try:
            from inference import get_model
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise ImportError(
                "Roboflow backend needs the `inference` package: pip install -r requirements-inference.txt"
            ) from exc
        self.model_id = model_id
        self._model = get_model(model_id=model_id, api_key=api_key or os.getenv("ROBOFLOW_API_KEY"))

    def predict(self, image: np.ndarray, confidence: float) -> sv.Detections:
        result = self._model.infer(image, confidence=confidence)[0]
        return sv.Detections.from_inference(result)


class MockModel:
    """Deterministic offline backend for smoke tests / demos — not real predictions."""

    CLASSES = ("car", "truck", "boat")

    def __init__(self, seed: int = 7, n: int = 12):
        self.seed, self.n = seed, n

    def predict(self, image: np.ndarray, confidence: float) -> sv.Detections:
        rng = np.random.default_rng(self.seed)
        h, w = image.shape[:2]
        xy = rng.uniform([0, 0], [w * 0.9, h * 0.9], size=(self.n, 2))
        wh = rng.uniform(20, 60, size=(self.n, 2))
        boxes = np.hstack([xy, np.minimum(xy + wh, [w, h])])
        # duplicate the first three boxes with slight jitter so NMS has something to remove
        dupes = boxes[:3] + rng.uniform(-3, 3, size=(3, 4))
        xyxy = np.vstack([boxes, dupes]).astype(np.float32)
        class_id = np.concatenate([rng.integers(0, len(self.CLASSES), self.n), np.zeros(3, int)])
        class_id[:3] = 0  # originals of the jittered duplicates share their class
        conf = rng.uniform(0.2, 0.95, size=len(xyxy)).astype(np.float32)
        det = sv.Detections(xyxy=xyxy, confidence=conf, class_id=class_id)
        det.data[CLASS_NAME_KEY] = np.array([self.CLASSES[i] for i in class_id])
        return det[det.confidence >= confidence]


def build_model(backend: str, model_id: str) -> DetectionModel:
    if backend == "mock":
        return MockModel()
    if backend == "roboflow":
        return RoboflowModel(model_id)
    raise ValueError(f"unknown backend {backend!r}")


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def load_image(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return image


def iter_tiles(source: str | Path) -> Iterator[Path]:
    """Yield one path for a file, or every image in a directory (sorted) for batch mode."""
    source = Path(source)
    if source.is_file():
        yield source
        return
    if not source.is_dir():
        raise FileNotFoundError(source)
    yield from sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def run_batch(
    model: DetectionModel, paths: Iterable[Path], confidence: float
) -> Iterator[tuple[Path, np.ndarray, sv.Detections]]:
    for path in paths:
        image = load_image(path)
        yield path, image, model.predict(image, confidence)
