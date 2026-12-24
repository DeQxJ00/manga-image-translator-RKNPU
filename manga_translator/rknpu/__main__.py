"""Run detection, OCR and optional mask-based inpainting without a translation provider."""
import argparse
import asyncio
import sys
from pathlib import Path

import cv2
import torch

from .. import ocr
from ..config import Ocr
from . import enabled
from .pipeline import process


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("/output"))
    parser.add_argument("--ocr", choices=("32px", "48px", "48px_ctc"), default="48px")
    parser.add_argument("--erase", action="store_true", help="Run CTD mask and AOT on all detected text")
    args = parser.parse_args()
    if not enabled():
        parser.error("Enable MANGA_RKNPU=1 before starting the worker")
    if len(set(p.stem for p in args.inputs)) != len(args.inputs):
        parser.error("Input basenames must be unique within a batch")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    engine = Ocr(args.ocr)
    if not ocr.get_ocr(engine).is_downloaded():
        raise FileNotFoundError(f"Missing {engine.value} checkpoint or alphabet under models/ocr")
    with torch.no_grad():
        for source in args.inputs:
            await process(source, args.output, engine, args.erase)


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:
        import uvicorn
        from .original import app

        uvicorn.run(app, host="0.0.0.0", port=8765, workers=1, proxy_headers=False)
    else:
        asyncio.run(main())
