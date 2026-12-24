"""Local administration and single-image diagnostic runs."""
import asyncio
import base64
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from fastapi import Request, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from ..config import Config
from . import settings, upscale
from .report import active

STAGES = ("detection", "ocr", "textline_merge", "translating", "mask-generation", "inpainting", "rendering")


class StageDone(BaseException):
    """Exit the pipeline without triggering stage error recovery."""


def snapshot(stage, ctx):
    lab = settings.current.get()["_test"]
    report = active.get()
    start = perf_counter()
    src = {"inpainting": ctx.img_inpainted, "rendering": ctx.img_rendered}.get(stage, ctx.img_rgb)
    if stage == "upscaling":
        src = np.asarray(ctx.upscaled.convert("RGB"))
    h, w = src.shape[:2]
    scale = 1 if stage == "upscaling" and stage == lab["stage"] and not lab["compact"] else min(1, 1200 / max(h, w))
    img = cv2.resize(src, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    boxes = []
    texts = []
    if stage == "mask-generation":
        mask = cv2.resize(ctx.mask.squeeze(), img.shape[1::-1]) > 0
        img[mask] = img[mask]*0.35 + np.array([165, 30, 40])
    elif stage in STAGES[:4]:
        lines = stage in STAGES[:2]
        for obj in (ctx.textlines if lines else ctx.text_regions) or []:
            pts = np.asarray(obj.pts if lines else obj.lines).reshape(-1, 4, 2)
            cv2.polylines(img, np.rint(pts*scale).astype(np.int32), True, (0, 155, 255), 2)
            text = getattr(obj, "text", "")
            if lines:
                boxes.append(dict(points=np.rint(pts[0]).astype(int).tolist(), text=str(text or "")))
            if stage == "translating":
                text = f"{text} → {obj.translation}"
            if text:
                texts.append(str(text))
    fmt = "png" if stage == "upscaling" and stage == lab["stage"] and not lab["compact"] else "jpeg"
    jpg = cv2.imencode("." + fmt, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1]
    lab["previews"].append(dict(stage=stage, texts=texts, boxes=boxes,
                               width=w, height=h, image=f"data:image/{fmt};base64," + base64.b64encode(jpg).decode()))
    elapsed = perf_counter()-start
    report.start += elapsed
    report.since += elapsed
    if stage == lab["stage"]:
        raise StageDone(ctx)


def mount(app, executor):
    from server.request_extraction import to_pil_image
    lock = asyncio.Lock()

    @app.get("/settings/translation")
    @app.get("/settings/models")
    async def page():
        return FileResponse(Path(__file__).resolve().parents[2] / "server/settings.html",
                            headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})

    server = Path(__file__).resolve().parents[2] / "server"
    guide_files = {"00.jpg", "mask.jpg", "archive-6.png", "archive-50.png"}
    guide_files.update("up-" + key + ".png" for key in ("cunet", "manga", "real", "video", "sr"))
    guide_files.update("det-" + key + ".jpg" for key in ("default", "ctd", "paddle", "craft", "none"))
    guide_files.update(prefix + key + ".jpg" for prefix in ("ocr-", "default-ocr-") for key in ("48px", "32px", "48px_ctc"))
    guide_files.update("fix-" + key + ".jpg" for key in ("default", "lama_large", "lama_mpe", "sd", "none", "original"))

    @app.get("/settings/guide")
    async def guide():
        return FileResponse(server / "guide.html", headers={"Cache-Control": "no-cache"})

    @app.get("/settings/guide/data")
    async def guide_data():
        return FileResponse(server / "guide.json", headers={"Cache-Control": "no-cache"})

    @app.get("/settings/guide/media/{name}")
    async def guide_image(name: str):
        from .runtime import models
        path = models() / "guide00" / name
        if name not in guide_files or path.is_symlink() or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/settings/jobs", include_in_schema=False)
    async def jobs_page():
        return FileResponse(server / "jobs.html", headers={"Cache-Control": "no-store"})

    @app.get("/settings/navigation.js", include_in_schema=False)
    async def navigation():
        return FileResponse(server / "navigation.js", media_type="text/javascript",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/settings/common.css", include_in_schema=False)
    async def common_styles():
        return FileResponse(server / "common.css", media_type="text/css",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/settings/model-settings.js")
    async def model_script():
        return FileResponse(Path(__file__).resolve().parents[2] / "server/model-settings.js",
                            media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/api/settings/sample/{name}")
    async def sample(name: str):
        if name not in settings.samples():
            raise HTTPException(404)
        return FileResponse(Path("/samples") / name, media_type="image/jpeg",
                            headers={"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"})

    @app.get("/api/settings")
    async def get():
        return JSONResponse(settings.public(settings.read()), headers={"Cache-Control": "no-store"})

    @app.post("/api/settings")
    async def save(request: Request):
        try:
            return settings.update(await request.json())
        except (TypeError, KeyError, AttributeError, ValueError) as exc:
            detail = str(exc) if str(exc).startswith(("请", "此模型", "设置已")) else "请检查设置格式及地址"
            raise HTTPException(422, detail) from None

    @app.post("/api/settings/test")
    async def test(image: UploadFile, params: str = Form(...)):
        if lock.locked():
            raise HTTPException(409, "已有测试运行中")
        async with lock:
            try:
                p = json.loads(params)
                stage = p["stage"]
                modes = p.get("modes", {})
                settings.validate_modes(modes)
                translator = p.get("translator", "original") if stage in STAGES[3:] else "original"
                if (stage not in (*STAGES, "upscaling") or translator not in (*settings.ENV, "original")
                        or p["detector"] == "dbconvnext" or p["ocr"] == "mocr"
                        or p["target_lang"] not in ("CHS","CHT","ENG","JPN","KOR")
                        or not 256 <= int(p["inpainting_size"]) <= 2560
                        or not 256 <= int(p["detection_size"]) <= 2560):
                    raise ValueError
                if translator in settings.ENV and not settings.configured(settings.read(), translator):
                    raise HTTPException(422, "请先配置该翻译服务")
                key = p.get("upscaler", "off")
                if stage == "upscaling" and key == "off":
                    raise HTTPException(422, "请先选择放大模型")
                up = {} if key == "off" else dict(upscaler=key, upscale_ratio=upscale.PROFILES[key][1])
                size = p.get("font_size")
                offset = p.get("font_size_offset", 0)
                if (size is not None and not 1 <= size <= 256) or not -64 <= offset <= 64:
                    raise ValueError
                render = dict(font=p.get("font", "auto"), font_size=size, font_size_floor=p.get("font_size_floor"),
                              font_size_minimum=1 if size else -1, font_size_offset=0 if size else offset)
                config = Config(upscale=up, render=render, detector=dict(detector=p["detector"], detection_size=p["detection_size"]),
                                ocr=dict(ocr=p["ocr"]),
                                inpainter=dict(inpainter=p["inpainter"], sd_steps=p["sd_steps"],
                                               inpainting_size=p["inpainting_size"]),
                                translator=dict(translator=translator, target_lang=p["target_lang"]))
                config._lab = dict(stage=stage, modes=modes, previews=[], compact=p.get("compact") is True)
                img = await to_pil_image(await image.read())
                if up:
                    limit = upscale.pixel_limit(config._lab)
                    if img.width * img.height * up["upscale_ratio"]**2 > limit:
                        raise HTTPException(422, f"放大后超过 {limit // 10000} 万像素，请换较小的图片或倍率")
                    upscale.check(img, key, up["upscale_ratio"], config._lab)
            except (TypeError, KeyError, AttributeError, ValueError, OSError):
                raise HTTPException(422, "请检查图片、模型或核心模式") from None
            try:
                ctx = await executor.sent(img, config)
                return {"report": ctx.report, "previews": config._lab["previews"]}
            except Exception:
                raise HTTPException(500, "推理失败，请检查模型和服务连接") from None
