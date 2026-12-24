"""Upload validation for the upstream Rockchip server."""
import io

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 12_000_000


def validate(data, *, chapter=False):
    if not chapter and len(data) > MAX_BYTES:
        raise HTTPException(413, "图片不能超过 16 MiB")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG", "WEBP") or getattr(image, "is_animated", False):
                raise HTTPException(415, "只支持静态 JPEG、PNG 和 WebP")
            if not chapter and (image.width * image.height > MAX_PIXELS or max(image.size) > 8192):
                raise HTTPException(413, "最多 1200 万像素，单边最多 8192 像素")
            image.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        raise HTTPException(415, "无法解码图片，请检查文件格式") from None
