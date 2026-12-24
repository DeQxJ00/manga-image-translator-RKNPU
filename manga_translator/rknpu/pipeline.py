"""Shared CLI and HTTP inference. All input paths are local to the worker."""
import json
import time

import cv2
import numpy as np

from .. import detection, inpainting, ocr
from ..config import Detector, Inpainter, OcrConfig
from .vision import ctd_mask


async def process(source, target, engine, erase):
    start = time.monotonic()
    bgr = cv2.imread(str(source))
    if bgr is None:
        raise ValueError(f"Cannot decode {source}")
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    regions, _, _ = await detection.dispatch(
        Detector.default, image, 2048, 0.5, 0.7, 2.3, False, False, False
    )
    detected = time.monotonic()
    accepted = []
    if regions:
        accepted = await ocr.dispatch(engine, image, regions, OcrConfig(ocr=engine))
    recognized = time.monotonic()
    rows = [{"pts": r.pts.tolist(), "text": r.text} for r in regions]
    result = {"source": source.name, "ocr": engine.value, "rows": rows,
              "accepted": len(accepted), "detect_s": detected - start,
              "ocr_s": recognized - detected}
    if erase:
        mask = ctd_mask(image)
        restored = await inpainting.dispatch(Inpainter.default, image, mask, None)
        if not np.array_equal(restored[mask == 0], image[mask == 0]):
            raise RuntimeError("Unmasked pixels changed")
        for suffix, array in ((".mask.png", mask), (".clean.png", restored[:, :, ::-1])):
            if not cv2.imwrite(str(target / (source.stem + suffix)), array):
                raise OSError(f"Cannot save image in {target}")
        result["mask_pixels"] = int(np.count_nonzero(mask))
        result["erase_s"] = time.monotonic() - recognized
    result["total_s"] = time.monotonic() - start
    (target / (source.stem + ".json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{source.name}: {len(rows)} regions, {len(accepted)} accepted, "
          f"{result['total_s']:.2f}s", flush=True)
    return result
