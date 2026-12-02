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

## Real-world result

![Detections on a NOAA aerial tile of downtown Pensacola, FL](docs/sample_preview.jpg)

Live run of `python run_workflow.py samples/sample_tile.jpg` on a 640×640 tile of downtown
Pensacola, FL (about 0.13 m/pixel), using the public Roboflow Universe model
[Aerial Traffic Detection v8](https://universe.roboflow.com/traffic-2tkio/aerial-traffic-detection):

| | |
|---|---|
| Detections kept | 16 (15 `car`, 1 `van`) |
| Correct | All 15 cars are real vehicles (confidence 0.39–0.89) |
| False positive | The `van` (0.51) is a planted street median |
| Missed | About 10 parked cars, mostly the curbside row on the right |
| Latency (Apple-silicon CPU) | load 3.4 ms · inference 46.8 ms · post-process 0.6 ms |

Three Universe models were compared on this tile. This one was the only one that found real
vehicles without boxing whole rooftops. The misses are expected: the model was trained on
drone imagery, where vehicles appear larger than in 13 cm aerial imagery. Fine-tuning on
aerial orthoimagery, or slicing tiles before inference, should improve recall (see Next steps).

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
│   └── sample_tile.jpg      # Real aerial tile (NOAA, public domain)
├── tests/
│   ├── test_postprocess.py  # Gate / filter / NMS / schema unit tests on mock detections
│   └── test_cli.py          # .env loader + offline CLI run
├── docs/
│   └── sample_preview.jpg   # Annotated output of a live run
├── run_workflow.py          # CLI with device detection and per-stage latency logging
└── README.md
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                                 # 21 tests, no GPU, network or API key needed
python run_workflow.py samples/sample_tile.jpg --backend mock   # offline end-to-end smoke test
```

Live Roboflow inference:

```bash
pip install -r requirements-inference.txt
echo "ROBOFLOW_API_KEY=your_private_key" > .env       # gitignored; or export the variable instead
python run_workflow.py samples/sample_tile.jpg
python run_workflow.py samples/                        # every image in the folder (batch mode)
```

Get a free private API key at app.roboflow.com → Settings → API Keys. `.env` is listed in
`.gitignore`, and real environment variables take precedence over it.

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

From the live run above (first detection shown):

```json
{
  "schema_version": "1.0",
  "device": "cpu",
  "tile": {"tile_id": "sample_tile", "source_path": "samples/sample_tile.jpg", "width": 640, "height": 640, "offset_x": 0, "offset_y": 0},
  "model": {"model_id": "aerial-traffic-detection/8", "model_version": "8", "backend": "roboflow"},
  "detections": [
    {
      "class_id": 1, "class_name": "car", "confidence": 0.8921,
      "bbox_px":   {"x_min": 320.0, "y_min": 35.0, "x_max": 361.0, "y_max": 83.0},
      "bbox_norm": {"x_min": 0.5, "y_min": 0.054688, "x_max": 0.564062, "y_max": 0.129688}
    }
  ],
  "timings": {"load_preprocess_ms": 3.44, "inference_ms": 46.84, "postprocess_serialize_ms": 0.56}
}
```

## Configuration

```yaml
model:
  model_id: "aerial-traffic-detection/8"   # swap for your own "<project>/<version>"
  backend: "roboflow"                      # or "mock"
device: "auto"                             # auto | cpu | cuda
postprocess:
  confidence_threshold: 0.40
  class_thresholds: {car: 0.35, bus: 0.50, truck: 0.50}
  allowed_classes: [car, van, minibus, truck, bus, trailer vehicle]   # empty = keep all
  nms: {iou_threshold: 0.50, class_agnostic: false}
```

CLI flags (`--backend`, `--device`, `--output-dir`, `--no-preview`) override the config.

## Next steps

- Fine-tune a model on aerial orthoimagery (10–30 cm/pixel) to recover the missed parked cars
- Slice tiles before inference (`supervision.InferenceSlicer`) so small vehicles appear larger to the model
- Tile a large orthomosaic, then use `offset_x` / `offset_y` to merge and NMS detections in mosaic coordinates
- Run the runner as a queue worker (Celery / Azure Functions) so the API only enqueues jobs and reads results
- Add georeferencing (pixel → lat/lon) from GeoTIFF metadata

## License and credits

Code: [MIT](LICENSE).

`samples/sample_tile.jpg` is cropped from NOAA National Geodetic Survey Emergency Response
Imagery (Hurricane Sally, flight `20200919a`). It is a work of the U.S. federal government
and in the public domain. Source: https://storms.ngs.noaa.gov/storms/sally/index.html

Model: [Aerial Traffic Detection v8](https://universe.roboflow.com/traffic-2tkio/aerial-traffic-detection)
on Roboflow Universe, called through the Roboflow API. No model weights are included in this repository.
