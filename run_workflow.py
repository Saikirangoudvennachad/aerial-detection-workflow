#!/usr/bin/env python
"""CLI: run detection on one tile or a directory of tiles and write JSON manifests.

Examples:
    python run_workflow.py samples/sample_tile.jpg
    python run_workflow.py samples/ --backend mock --no-preview
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from workflow.postprocess import postprocess, to_records
from workflow.runner import build_model, iter_tiles, load_image, resolve_device
from workflow.schemas import DetectionManifest, ModelMeta, TileMeta, Timings, WorkflowConfig
from workflow.visualizer import save_preview

log = logging.getLogger("aerial-workflow")


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from a local .env (gitignored) without overriding real env vars."""
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="image file or directory of tiles")
    p.add_argument("--config", default="configs/workflow_config.yaml")
    p.add_argument("--backend", choices=["roboflow", "mock"], help="override model.backend")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], help="override device")
    p.add_argument("--output-dir", help="override output.dir")
    p.add_argument("--no-preview", action="store_true", help="skip annotated preview images")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")

    cfg = WorkflowConfig.from_yaml(args.config)
    if args.backend:
        cfg.model.backend = args.backend
    device = resolve_device(args.device or cfg.device)
    out_dir = Path(args.output_dir or cfg.output.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    want_preview = cfg.output.save_preview and not args.no_preview

    log.info("model=%s backend=%s device=%s", cfg.model.model_id, cfg.model.backend, device)
    model = build_model(cfg.model.backend, cfg.model.model_id)
    model_meta = ModelMeta(model_id=cfg.model.model_id, model_version=cfg.model.model_version, backend=cfg.model.backend)

    tiles = list(iter_tiles(args.source))
    if not tiles:
        log.error("no images found in %s", args.source)
        return 1

    for path in tiles:
        t0 = time.perf_counter()
        image = load_image(path)
        h, w = image.shape[:2]
        t1 = time.perf_counter()
        raw = model.predict(image, confidence=cfg.postprocess.min_threshold)
        t2 = time.perf_counter()
        kept = postprocess(raw, cfg.postprocess)
        records = to_records(kept, width=w, height=h)
        t3 = time.perf_counter()

        manifest = DetectionManifest(
            device=device,
            tile=TileMeta(tile_id=path.stem, source_path=str(path), width=w, height=h),
            model=model_meta,
            detections=records,
            timings=Timings(
                load_preprocess_ms=round((t1 - t0) * 1e3, 2),
                inference_ms=round((t2 - t1) * 1e3, 2),
                postprocess_serialize_ms=round((t3 - t2) * 1e3, 2),
            ),
        )
        json_path = out_dir / f"{path.stem}.detections.json"
        json_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        if want_preview:
            save_preview(image, kept, out_dir / f"{path.stem}.preview.jpg")

        tm = manifest.timings
        log.info(
            "%s: raw=%d kept=%d | load %.1fms infer %.1fms post %.1fms | -> %s",
            path.name, len(raw), manifest.count,
            tm.load_preprocess_ms, tm.inference_ms, tm.postprocess_serialize_ms, json_path,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
