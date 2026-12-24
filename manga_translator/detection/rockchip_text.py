"""Fixed-size PaddleOCR DB and CRAFT+RefineNet detectors for RK3588."""
import cv2
import numpy as np

from .common import CommonDetector
from .ctd_utils.utils.db_utils import SegDetectorRepresenter
from .default_utils import craft_utils
from ..rknpu.runtime import Session, distribute
from ..rknpu.vision import _sections
from ..utils import Quadrilateral


def score_maps(image, size, name):
    paddle = name == "paddle"
    tile, stride = (512, 1) if paddle else (384, 2)
    h, w = image.shape[:2]
    scale = size / max(h, w)
    height, width = max(1, round(h * scale)), max(1, round(w * scale))
    pixels = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
    height += height % stride
    width += width % stride
    pixels = cv2.copyMakeBorder(pixels, 0, max(tile, height) - pixels.shape[0],
                                0, max(tile, width) - pixels.shape[1], cv2.BORDER_REPLICATE)
    maps = np.empty((1 if paddle else 2, height // stride, width // stride), np.float32)
    mean = np.array([.485, .456, .406], np.float32)
    std = np.array([.229, .224, .225], np.float32)
    jobs = [(y, top, bottom, x, left, right) for y, top, bottom in _sections(height, tile)
            for x, left, right in _sections(width, tile)]

    def worker(core, subset):
        with Session(name, (tile, tile, 3), outputs=2 if paddle else 1,
                     core=core or (4 if paddle else None)) as session:
            side = tile // stride
            for y, top, bottom, x, left, right in subset:
                y0, x0 = y // stride, x // stride
                crop = pixels[y0*stride:y0*stride+tile, x0*stride:x0*stride+tile]
                output = session.run((crop.astype(np.float32) / 255 - mean) / std)[0]
                patch = output.reshape(len(maps), side, side)
                a, b, c, d = top // stride, bottom // stride, left // stride, right // stride
                maps[:, a:b, c:d] = patch[:, a-y0:b-y0, c-x0:d-x0]
    distribute(name, jobs, worker)
    if not np.isfinite(maps).all():
        raise ValueError(f"Invalid {name} detection scores")
    return maps


class RockchipPaddle(CommonDetector):
    async def _detect(self, image, detect_size, text_threshold, box_threshold, unclip_ratio, verbose=False):
        h, w = image.shape[:2]
        scores = score_maps(image, detect_size, "paddle")
        post = SegDetectorRepresenter(thresh=text_threshold, box_thresh=box_threshold,
                                      unclip_ratio=unclip_ratio)
        boxes, confidence = post(None, scores[None], height=h, width=w)
        regions = [Quadrilateral(box.astype(int), "", float(prob))
                   for box, prob in zip(boxes[0], confidence[0]) if prob > box_threshold]
        mask = cv2.resize((scores[0] > text_threshold).astype(np.uint8) * 255,
                          (w, h), interpolation=cv2.INTER_NEAREST)
        return regions, mask, None


class RockchipCraft(CommonDetector):
    async def _detect(self, image, detect_size, text_threshold, box_threshold, unclip_ratio, verbose=False):
        h, w = image.shape[:2]
        text, links = score_maps(image, detect_size, "craft")
        boxes, polygons = craft_utils.getDetBoxes(text, links, text_threshold, box_threshold,
                                                  min(text_threshold, 0.4), True)
        mask = np.zeros((h, w), np.uint8)
        scale = np.array([w / text.shape[1], h / text.shape[0]], np.float32)
        regions = []
        for box, polygon in zip(boxes, polygons):
            points = np.asarray(box if polygon is None else polygon, np.float32) * scale
            cv2.fillPoly(mask, [points.astype(np.int32)], 255)
            center, (rw, rh), angle = cv2.minAreaRect(points)
            if rw * rh <= 10:
                continue
            rect = cv2.boxPoints((center, (1.2 * rw, 1.2 * rh), angle))
            regions.append(Quadrilateral(rect.astype(int), "", 1.0))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        return regions, cv2.dilate(mask, kernel), None
