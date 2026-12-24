"""CTD line detection and mask refinement on RK3588."""
import cv2
import numpy as np

from .common import CommonDetector
from .ctd_utils.utils.db_utils import SegDetectorRepresenter
from .ctd_utils.textmask import refine_mask
from ..utils import Quadrilateral
from ..rknpu.runtime import Session
from ..rknpu.vision import _tiled_maps


class RockchipCTD(CommonDetector):
    async def _detect(self, image, detect_size, text_threshold, box_threshold, unclip_ratio, verbose=False):
        h, w = image.shape[:2]
        scale = detect_size / max(h, w)
        resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
        lines, mask = _tiled_maps(resized, "ctd", (1024, 1024), ctd=True)
        post = SegDetectorRepresenter(thresh=text_threshold, box_thresh=box_threshold,
                                      unclip_ratio=unclip_ratio)
        boxes, scores = post(None, lines[None], height=h, width=w)
        regions = [Quadrilateral(points.astype(int), "", float(score))
                   for points, score in zip(boxes[0], scores[0]) if score > box_threshold]
        raw = cv2.resize(np.clip(mask[0] * 255, 0, 255).astype(np.uint8), (w, h))
        return regions, refine_mask(image, raw, regions, refine_mode=None), None
