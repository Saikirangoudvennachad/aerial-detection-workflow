"""Pydantic contracts: workflow config in, detection manifest out."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

# --------------------------------------------------------------------------- config


class NMSConfig(BaseModel):
    iou_threshold: float = Field(0.5, ge=0.0, le=1.0)
    class_agnostic: bool = False


class PostprocessConfig(BaseModel):
    confidence_threshold: float = Field(0.4, ge=0.0, le=1.0)
    class_thresholds: dict[str, float] = Field(default_factory=dict)
    allowed_classes: list[str] = Field(default_factory=list)
    nms: NMSConfig = Field(default_factory=NMSConfig)

    @model_validator(mode="after")
    def _check_thresholds(self) -> "PostprocessConfig":
        for name, value in self.class_thresholds.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"class_thresholds[{name!r}]={value} must be in [0, 1]")
        return self

    @property
    def min_threshold(self) -> float:
        """Lowest gate in use — the model is queried at this level so no class is starved."""
        return min([self.confidence_threshold, *self.class_thresholds.values()])


class ModelConfig(BaseModel):
    model_id: str
    model_version: str = "1"
    backend: Literal["roboflow", "mock"] = "roboflow"


class OutputConfig(BaseModel):
    dir: str = "outputs"
    save_preview: bool = True


class WorkflowConfig(BaseModel):
    model: ModelConfig
    device: Literal["auto", "cpu", "cuda"] = "auto"
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WorkflowConfig":
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))


# --------------------------------------------------------------------------- output


class PixelBBox(BaseModel):
    x_min: float = Field(ge=0)
    y_min: float = Field(ge=0)
    x_max: float = Field(ge=0)
    y_max: float = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "PixelBBox":
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("bbox must satisfy x_max > x_min and y_max > y_min")
        return self


class NormalizedBBox(PixelBBox):
    x_min: float = Field(ge=0, le=1)
    y_min: float = Field(ge=0, le=1)
    x_max: float = Field(ge=0, le=1)
    y_max: float = Field(ge=0, le=1)


class TileMeta(BaseModel):
    tile_id: str
    source_path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    offset_x: int = Field(0, description="Tile origin in the parent mosaic (px)")
    offset_y: int = 0


class ModelMeta(BaseModel):
    model_id: str
    model_version: str
    backend: str


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_px: PixelBBox
    bbox_norm: NormalizedBBox


class Timings(BaseModel):
    load_preprocess_ms: float
    inference_ms: float
    postprocess_serialize_ms: float

    @property
    def total_ms(self) -> float:
        return self.load_preprocess_ms + self.inference_ms + self.postprocess_serialize_ms


class DetectionManifest(BaseModel):
    schema_version: str = "1.0"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    device: str
    tile: TileMeta
    model: ModelMeta
    detections: list[Detection]
    timings: Timings | None = None

    @property
    def count(self) -> int:
        return len(self.detections)
