# Aerial Object Detection & Workflow POC

[![tests](https://github.com/Saikirangoudvennachad/aerial-detection-workflow/actions/workflows/tests.yml/badge.svg)](https://github.com/Saikirangoudvennachad/aerial-detection-workflow/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Stack:** Python 3.11+, Roboflow `inference` / `supervision`, OpenCV, Pydantic, Pytest

## Problem

Running object-detection models directly inside a web API server couples slow, compute-heavy
inference with lightweight HTTP handling, and tiled overhead imagery produces noisy, duplicate
detections along tile edges. This project is a decoupled, configurable detection pipeline that
processes overhead image tiles, applies confidence gating and Non-Maximum Suppression (NMS), and
writes schema-validated JSON detections that a backend can ingest directly.

## Layout

```
aerial-detection-workflow/
├── workflow/
│   ├── runner.py            # Single-tile / batch execution (Roboflow inference or offline mock)
│   ├── postprocess.py       # Confidence gating, class filtering, NMS, JSON serialisation
│   ├── schemas.py           # Pydantic config + output contract (bbox, class, confidence, tile meta)
│   └── visualizer.py        # Annotated preview images via supervision BoxAnnotator
├── configs/
│   └── workflow_config.yaml # Model ID, thresholds, NMS IoU, device flag
├── samples/
│   └── sample_tile.jpg      # Synthetic overhead test tile
├── tests/
│   └── test_postprocess.py  # Gate / filter / NMS / schema unit tests on mock detections
├── run_workflow.py          # CLI with device detection and per-stage latency logging
└── README.md
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                                 # 18 unit tests, no GPU or network needed
python run_workflow.py samples/sample_tile.jpg --backend mock   # offline end-to-end smoke test
```

Live Roboflow inference:

```bash
pip install -r requirements-inference.txt
export ROBOFLOW_API_KEY=...
python run_workflow.py samples/                        # every image in the folder (batch mode)
```

Outputs land in `outputs/`: `<tile>.detections.json` plus an optional `<tile>.preview.jpg`.

> The `mock` backend returns deterministic **random** boxes (with planted duplicates) so the
> pipeline, NMS and serialisation can be exercised without a model. It does not make real predictions.

## Design decisions

**Inference is separated from post-processing.** `runner.py` is the only module that touches a
model. Every backend returns a standard `supervision.Detections` (`xyxy`, `confidence`,
`class_id`, `data["class_name"]`). All filtering rules in `postprocess.py` are pure NumPy /
supervision functions, so they are unit-tested in under a second with no GPU or API calls.

**Confidence gating, then NMS.** Each detection is checked against its class threshold from
`class_thresholds`, or the default `confidence_threshold` if its class has none. The model
itself is queried at the *lowest* threshold in use (`PostprocessConfig.min_threshold`), so a
low per-class override is never starved by a higher global value. NMS can be class-aware or
class-agnostic (`nms.class_agnostic`) and removes duplicate boxes, such as the same roof
detected on two adjacent tile edges.

**Hardware-aware, instrumented runs.** `resolve_device()` uses CUDA only when ONNX Runtime
exposes `CUDAExecutionProvider`, and fails loudly if `device: cuda` is forced without one. Each
manifest records three timings: load/preprocess, model inference, and
post-processing/serialisation.

**JSON contract ready for the backend.** Every record passes through Pydantic (`schemas.py`):
pixel and normalised bounding boxes (clipped to the tile, inverted boxes rejected), confidence,
class id/label, tile metadata (including the tile's offset in the parent mosaic), and model
id/version. Downstream services can validate payloads with the same models.

### Example output

```json
{
  "schema_version": "1.0",
  "device": "cpu",
  "tile": {"tile_id": "sample_tile", "width": 640, "height": 640, "offset_x": 0, "offset_y": 0, "...": "..."},
  "model": {"model_id": "yolov8n-640", "model_version": "1", "backend": "roboflow"},
  "detections": [
    {
      "class_id": 0, "class_name": "car", "confidence": 0.9259,
      "bbox_px":   {"x_min": 172.9, "y_min": 503.17, "x_max": 218.06, "y_max": 543.73},
      "bbox_norm": {"x_min": 0.27015, "y_min": 0.786198, "x_max": 0.340726, "y_max": 0.849580}
    }
  ],
  "timings": {"load_preprocess_ms": 0.9, "inference_ms": 0.2, "postprocess_serialize_ms": 0.3}
}
```

## Configuration

```yaml
model:
  model_id: "yolov8n-640"     # swap for your aerial model, e.g. "workspace/aerial-vehicles/3"
  backend: "roboflow"         # or "mock"
device: "auto"                # auto | cpu | cuda
postprocess:
  confidence_threshold: 0.40
  class_thresholds: {car: 0.50, truck: 0.45, boat: 0.35}
  allowed_classes: []         # empty = keep all
  nms: {iou_threshold: 0.50, class_agnostic: false}
```

CLI flags (`--backend`, `--device`, `--output-dir`, `--no-preview`) override the config.

## Next steps

- Tile a large orthomosaic, then use `offset_x` / `offset_y` to merge and NMS detections in mosaic coordinates
- Run the runner as a queue worker (Celery / Azure Functions) so the API only enqueues jobs and reads results
- Add georeferencing (pixel → lat/lon) from GeoTIFF metadata

## License

[MIT](LICENSE)
