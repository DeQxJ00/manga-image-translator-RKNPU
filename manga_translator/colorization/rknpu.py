"""Manga Colorization v2 for RK3588. Keep the source line art at full resolution."""
import math

import numpy as np
from PIL import Image

from .common import CommonColorizer
from ..rknpu.runtime import Session

NAME = "mc2_320"
SIZE = 320


def predict(model, sketch):
    # Letterbox without stretching the page. The generator includes zero hints.
    sketch.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    w, h = sketch.size
    x, y = (SIZE - w) // 2, (SIZE - h) // 2
    canvas = np.ones((SIZE, SIZE, 1), dtype=np.float32)
    canvas[y:y+h, x:x+w, 0] = np.asarray(sketch) / 255.0
    rgb = model.run(canvas)[0].reshape(3, SIZE, SIZE).transpose(1, 2, 0)
    rgb = np.clip((rgb[y:y+h, x:x+w] + 1) * 127.5, 0, 255).round().astype(np.uint8)
    return Image.fromarray(rgb).convert("YCbCr").split()[1:]


def color_channels(model, gray):
    # Very wide spreads and long strips lose most of the short axis on a
    # square canvas. Overlap adjacent crops and feather only their chroma.
    horizontal = gray.width >= gray.height
    length, short = max(gray.size), min(gray.size)
    count = 1 if length <= 2 * short else min(8, math.ceil(length / (1.6 * short)))
    margin = length // (8 * count)
    channels = [Image.new("L", gray.size) for _ in range(2)]
    for i in range(count):
        start = max(0, length * i // count - margin)
        end = min(length, length * (i + 1) // count + margin)
        box = (start, 0, end, short) if horizontal else (0, start, short, end)
        size = (end - start, short) if horizontal else (short, end - start)
        mask = None
        if i and margin:
            ramp = np.full(end - start, 255, dtype=np.uint8)
            ramp[:2*margin] = np.linspace(0, 255, 2 * margin)
            mask = Image.fromarray(ramp[None, :] if horizontal else ramp[:, None]).resize(size)
        for channel, crop in zip(channels, predict(model, gray.crop(box))):
            channel.paste(crop.resize(size, Image.Resampling.BICUBIC), box, mask)
    return channels


class MangaColorizationV2(CommonColorizer):
    async def _colorize(self, image, colorization_size, **kwargs):
        gray = image.convert("L")
        alpha = None
        sketch = gray
        if "A" in image.getbands() or "transparency" in image.info:
            alpha = image.convert("RGBA").getchannel("A")
            sketch = Image.new("L", image.size, 255)
            sketch.paste(gray, mask=alpha)
        with Session(NAME, (SIZE, SIZE, 1)) as model:
            chroma = color_channels(model, sketch)
        result = Image.merge("YCbCr", (gray, *chroma)).convert("RGB")
        if alpha is not None:
            result.putalpha(alpha)
        return result
