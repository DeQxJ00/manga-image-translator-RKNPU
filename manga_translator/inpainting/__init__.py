from typing import Optional

import cv2
import numpy as np

from .common import CommonInpainter, OfflineInpainter
from ..config import Inpainter, InpainterConfig
from ..rknpu import enabled, worker_only


class RockchipTiled(CommonInpainter):
    def repair(self, image, mask):
        raise NotImplementedError

    async def _inpaint(self, image, mask, config, inpainting_size=1024, verbose=False):
        h, w = image.shape[:2]
        if inpainting_size <= 0 or max(h, w) <= inpainting_size:
            return self.repair(image, mask)
        scale = inpainting_size / max(h, w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        holes = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
        restored = cv2.resize(self.repair(small, holes), (w, h), interpolation=cv2.INTER_CUBIC)
        return np.where((mask > 0)[..., None], restored, image)


class RockchipAOT(RockchipTiled):
    def repair(self, image, mask):
        from ..rknpu.vision import inpaint
        return inpaint(image, mask)


class RockchipLaMa(RockchipTiled):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant

    def repair(self, image, mask):
        from ..rknpu.lama import repair
        return repair(image, mask, self.variant)


class RockchipSD(CommonInpainter):
    async def _inpaint(self, image, mask, config, inpainting_size=1024, verbose=False):
        from ..rknpu.diffusion import repair
        return repair(image, mask, getattr(config, "sd_steps", 6))


INPAINTERS = {}
if not worker_only():
    from .inpainting_aot import AotInpainter
    from .inpainting_lama_mpe import LamaMPEInpainter, LamaLargeInpainter
    from .inpainting_sd import StableDiffusionInpainter
    from .none import NoneInpainter
    from .original import OriginalInpainter

    INPAINTERS.update({
        Inpainter.default: AotInpainter,
        Inpainter.lama_large: LamaLargeInpainter,
        Inpainter.lama_mpe: LamaMPEInpainter,
        Inpainter.sd: StableDiffusionInpainter,
        Inpainter.none: NoneInpainter,
        Inpainter.original: OriginalInpainter,
    })
if enabled():
    from .none import NoneInpainter
    from .original import OriginalInpainter
    INPAINTERS[Inpainter.none] = NoneInpainter
    INPAINTERS[Inpainter.original] = OriginalInpainter
    INPAINTERS[Inpainter.default] = RockchipAOT
    if worker_only():
        from functools import partial
        INPAINTERS[Inpainter.lama_large] = partial(RockchipLaMa, "large")
        INPAINTERS[Inpainter.lama_mpe] = partial(RockchipLaMa, "mpe")
        INPAINTERS[Inpainter.sd] = RockchipSD
inpainter_cache = {}


def clean_balloon_residue(image, mask, regions):
    """Remove small LaMa artifacts from masked text on otherwise white paper."""
    height, width = image.shape[:2]
    for region in regions:
        if not region.translation or not region.translation.strip():
            continue
        for line in region.lines:
            x, y, w, h = cv2.boundingRect(line)
            # Require a complete, uniform 3px ring around the OCR polygon.
            if x < 3 or y < 3 or x + w + 3 > width or y + h + 3 > height:
                continue
            rect = np.s_[y-3:y+h+3, x-3:x+w+3]
            tile = image[rect]
            inside = np.zeros(tile.shape[:2], np.uint8)
            cv2.fillConvexPoly(inside, line - (x - 3, y - 3), 1)
            ring = cv2.dilate(inside, np.ones((7, 7), np.uint8)) > inside
            color = np.median(tile[ring], axis=0)
            if color.min() < 245:
                continue
            flat = cv2.inRange(tile, color - 8, color + 8) != 0
            if flat[ring].mean() < 0.98 or flat[inside != 0].mean() < 0.85:
                continue

            # Preserve connected artwork and every pixel outside the replacement mask.
            if not ((inside != 0) & ~flat).any():
                continue
            _, labels, stats, _ = cv2.connectedComponentsWithStats((~flat).astype(np.uint8))
            small = (stats[:, cv2.CC_STAT_WIDTH] <= min(w, h)) & (stats[:, cv2.CC_STAT_HEIGHT] <= min(w, h))
            small[0] = False
            small[labels[(inside == 0) | (mask[rect] < 127)]] = False
            tile[small[labels]] = color


def get_inpainter(key: Inpainter, *args, **kwargs) -> CommonInpainter:
    if key not in INPAINTERS:
        raise ValueError(f'Could not find inpainter for: "{key}". Choose from the following: %s' % ','.join(INPAINTERS))
    if not inpainter_cache.get(key):
        inpainter = INPAINTERS[key]
        inpainter_cache[key] = inpainter(*args, **kwargs)
    return inpainter_cache[key]

async def prepare(inpainter_key: Inpainter, device: str = 'cpu'):
    inpainter = get_inpainter(inpainter_key)
    if isinstance(inpainter, OfflineInpainter):
        await inpainter.download()
        await inpainter.load(device)

async def dispatch(inpainter_key: Inpainter, image: np.ndarray, mask: np.ndarray, config: Optional[InpainterConfig], inpainting_size: int = 1024, device: str = 'cpu', verbose: bool = False) -> np.ndarray:
    inpainter = get_inpainter(inpainter_key)
    if isinstance(inpainter, OfflineInpainter):
        await inpainter.load(device)
    config = config or InpainterConfig()
    return await inpainter.inpaint(image, mask, config, inpainting_size, verbose)

async def unload(inpainter_key: Inpainter):
    inpainter_cache.pop(inpainter_key, None)
