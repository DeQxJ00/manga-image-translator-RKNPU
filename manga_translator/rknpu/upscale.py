"""Tiled RGB super-resolution on RK3588."""
import numpy as np
import cv2
from PIL import Image

from .runtime import Session, distribute, models

# Weight stem, native scale, stride, border
PROFILES = {
    "waifu2x": ("cunet", 2, 96, 18),
    "manga": ("manga", 2, 96, 16),
    "real": ("real", 2, 96, 16),
    "video": ("video", 4, 96, 16),
    "esrgan": ("sr", 4, 48, 8),
}
MAX_PIXELS = 16_000_000


def available():
    return [key for key, (stem, *_) in PROFILES.items()
            if (models() / "upscale" / (stem + ".rknn")).is_file()]


def pixel_limit(lab):
    # A thumbnail-only super-resolution benchmark stops before detection.
    return 32_000_000 if lab and lab.get("compact") and lab.get("stage") == "upscaling" else MAX_PIXELS


def check(image, key, ratio, lab=None):
    if key not in available() or ratio != PROFILES[key][1]:
        raise ValueError("Unsupported or missing RKNN upscaler or incorrect scale")
    if image.width * image.height * ratio**2 > pixel_limit(lab):
        raise ValueError("Upscaled image exceeds pixel limit")


def upscale(image, key, ratio):
    from .settings import current
    check(image, key, ratio, (current.get() or {}).get("_test"))
    stem, scale, step, pad = PROFILES[key]
    name = "upscale/" + stem
    tile = step + 2 * pad
    side = 192 if stem == "cunet" else tile * scale
    off = (side - step * scale) // 2
    w, h = image.size
    src = cv2.copyMakeBorder(np.asarray(image.convert("RGB")), pad, pad+step,
                             pad, pad+step, cv2.BORDER_REPLICATE)
    out = np.empty((h*scale, w*scale, 3), np.uint8)
    jobs = [(i, j) for i in range(0, h, step) for j in range(0, w, step)]

    def worker(core, batch):
        with Session(name, (tile, tile, 3), core=core) as session:
            for i, j in batch:
                x = src[i:i+tile, j:j+tile]
                if stem == "sr":
                    x = x[:, :, ::-1].astype(np.float32) / 255
                y = session.run(x, uint8=stem != "sr")[0].reshape(3, side, side).transpose(1, 2, 0)
                if stem == "sr":
                    y = y[:, :, ::-1]
                target = out[i*scale:(i+step)*scale, j*scale:(j+step)*scale]
                u, v = target.shape[:2]
                target[:] = np.clip(y[off:off+u, off:off+v]*255 + .5, 0, 255)

    distribute(name, jobs, worker)
    result = Image.fromarray(out)
    if "A" in image.getbands() or "transparency" in image.info:
        result.putalpha(image.convert("RGBA").getchannel("A").resize(result.size, Image.Resampling.LANCZOS))
    return result
