"""Suwayomi HTTP conversions. Clients send just a multipart image."""
import asyncio
import io
import logging
import socket
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import settings, upscale

LOG = logging.getLogger("uvicorn.error")
Colorizer = Literal["none", "mc2"]
ColorizerForm = Annotated[Colorizer | None, Form(description="none 关闭，mc2 上色，省略沿用 Suwayomi 设置（默认关闭）")]
Scale = Literal["waifu2x", "manga", "real", "video", "esrgan"]


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    translator: str = "custom_openai"
    target_lang: Literal["CHS", "CHT", "ENG", "JPN", "KOR"] = "CHS"
    colorizer: Colorizer = "none"
    detector: Literal["default", "ctd", "paddle", "craft"] = "default"
    detection_size: Literal[1024, 1536, 2048, 2560] = 1536
    ocr: Literal["48px", "32px", "48px_ctc"] = "48px"
    inpainter: Literal["default", "lama_large", "lama_mpe", "sd", "none", "original"] = "lama_large"
    inpainting_size: Literal[516, 1024, 1536, 2048, 2560] = 2048
    sd_steps: Literal[6, 50] = 6
    font: str = "auto"
    font_size: int | None = Field(None, ge=1, le=256)
    font_size_floor: int | None = Field(None, ge=1, le=128)
    font_size_offset: int = Field(0, ge=-64, le=64)
    direction: Literal["auto", "horizontal", "vertical"] = "auto"
    pre_scale: Scale | Literal["off"] = "off"
    restore: bool = True
    page_parallel: bool = True
    batch_limit: int = Field(18, ge=1, le=100)
    upscaler: Scale = "waifu2x"
    size_match: Literal["all", "any"] = "all"
    min_width: int | None = Field(None, ge=1)
    max_width: int | None = Field(1200, ge=1)
    min_height: int | None = Field(None, ge=1)
    max_height: int | None = Field(None, ge=1)

    pre_size_match: Literal["all", "any"] = "all"
    pre_min_width: int | None = Field(None, ge=1)
    pre_max_width: int | None = Field(1200, ge=1)
    pre_min_height: int | None = Field(None, ge=1)
    pre_max_height: int | None = Field(None, ge=1)

    def ranges(self, pre):
        if pre:
            return ((self.pre_min_width, self.pre_max_width), (self.pre_min_height, self.pre_max_height))
        return ((self.min_width, self.max_width), (self.min_height, self.max_height))

    @model_validator(mode="after")
    def check_ranges(self):
        for low, high in self.ranges(False) + self.ranges(True):
            if low is not None and high is not None and low > high:
                raise ValueError("最小尺寸不能超过最大尺寸")
        return self

    def matches_size(self, width, height, *, pre=False):
        checks = []
        for value, (low, high) in zip((width, height), self.ranges(pre)):
            if low is not None or high is not None:
                checks.append((low is None or value >= low) and (high is None or value <= high))
        mode = self.pre_size_match if pre else self.size_match
        return not checks or (all(checks) if mode == "all" else any(checks))

    def translation(self, size=None):
        from ..config import Config
        if self.translator not in settings.ENV:
            raise ValueError("请选择支持的翻译服务")
        up = {}
        if self.pre_scale != "off" and (size is None or self.matches_size(*size, pre=True)):
            up = dict(upscaler=self.pre_scale, upscale_ratio=upscale.PROFILES[self.pre_scale][1],
                      revert_upscaling=self.restore)
        return Config(
            upscale=up,
            colorizer=dict(colorizer=self.colorizer, colorization_size=320, denoise_sigma=-1),
            detector=dict(detector=self.detector, detection_size=self.detection_size),
            ocr=dict(ocr=self.ocr),
            translator=dict(translator=self.translator, target_lang=self.target_lang),
            inpainter=dict(inpainter=self.inpainter, inpainting_size=self.inpainting_size, sd_steps=self.sd_steps),
            render=dict(font=self.font, direction=self.direction, font_size=self.font_size,
                        font_size_floor=self.font_size_floor, font_size_minimum=1 if self.font_size else -1,
                        font_size_offset=0 if self.font_size else self.font_size_offset),
        )


def public(data):
    try:
        host = socket.gethostbyname(socket.gethostname())
    except OSError:
        host = None
    return dict(profile=Profile(**data.get("suwayomi", {})).model_dump(), container_ip=host,
                chapter_providers=list(settings.CHAT))


def require_colorizer(profile):
    if profile.colorizer == "mc2" and "mc2" not in settings.available_models():
        raise ValueError("缺少上色模型 models/rknpu/mc2_320.rknn")


def translation_profile(data, colorizer=None):
    values = dict(data.get("suwayomi", {}))
    if colorizer is not None:
        values["colorizer"] = colorizer
    profile = Profile(**values)
    try:
        require_colorizer(profile)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return profile


def single_result(ctx, profile):
    if any((r.translation or "").strip() and r.translation.strip() != r.text.strip()
           for r in ctx.text_regions or []):
        return "translated", ctx.result
    if profile.colorizer == "mc2" and ctx.img_colorized is not None:
        return "colorized", ctx.img_colorized
    return ("unchanged" if ctx.text_regions else "no-text"), None


def validate_profile(payload):
    profile = Profile.model_validate(payload)
    require_colorizer(profile)
    profile.translation()
    return profile.model_dump()


def enlarge(image, key, data, cache=None):
    if cache and cache.models:
        if key != "waifu2x":
            cache.release()
        else:
            from .runtime import sessions
            with cache.task():
                token = sessions.set(cache.models)
                try:
                    return enlarge(image, key, data)
                finally:
                    sessions.reset(token)
    token = settings.current.set(data)
    try:
        return upscale.upscale(image, key, upscale.PROFILES[key][1])
    finally:
        settings.current.reset(token)


def png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def mount(app, executor):
    from server.request_extraction import get_ctx, to_pil_image

    @app.get("/settings/api", include_in_schema=False)
    async def page():
        return FileResponse(Path(__file__).resolve().parents[2] / "server/suwayomi.html",
                            headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})

    async def convert(req, upload, translate, colorizer=None):
        started = perf_counter()
        raw = await upload.read()
        image = await to_pil_image(raw)

        def reply(status, result=None):
            headers = {"Cache-Control": "no-store", "X-Suwayomi-Result": status,
                       "X-Elapsed-Ms": str(round((perf_counter() - started) * 1000))}
            if result is None:
                return Response(raw, media_type=Image.MIME[image.format], headers=headers)
            return Response(result, media_type="image/png", headers=headers)

        data = settings.read()
        profile = translation_profile(data, colorizer) if translate else Profile(**data.get("suwayomi", {}))
        try:
            if translate:
                if not settings.configured(data, profile.translator):
                    return reply("not-configured")
                config = profile.translation(image.size)
                if profile.translator in settings.CHAT and hasattr(executor, "translate_single"):
                    ctx = await executor.translate_single(req, data, image, config)
                else:
                    ctx = await get_ctx(req, config, raw)
                status, output = single_result(ctx, profile)
                if output is None:
                    return reply(status)
            else:
                status = "upscaled"
                if not profile.matches_size(*image.size):
                    return reply("skipped-size")
                # Serialize with translation on the same board worker. No OCR or provider calls.
                output = await asyncio.get_running_loop().run_in_executor(
                    executor.pool, enlarge, image, profile.upscaler, data, getattr(executor, "residents", None))
            return reply(status, await asyncio.to_thread(png, output))
        except Exception as exc:
            LOG.warning("Suwayomi %s failed (%s), preserving original", req.url.path, type(exc).__name__)
            return reply("fallback")

    @app.post("/translate/single", tags=["Suwayomi"], response_class=Response)
    async def translate(req: Request, image: UploadFile, colorizer: ColorizerForm = None):
        return await convert(req, image, True, colorizer)

    @app.post("/upscale", tags=["Suwayomi"], response_class=Response)
    async def upscale_only(req: Request, image: UploadFile):
        return await convert(req, image, False)
