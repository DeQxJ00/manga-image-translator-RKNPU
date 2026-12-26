"""Run the upstream server with one in-process Rockchip executor."""
import asyncio
from contextvars import copy_context
from copy import copy
import logging

import cv2
from fastapi.responses import JSONResponse
from manga_translator import MangaTranslator
from server.main import app, executor_instances, RESULT_ROOT
from . import settings, admin, suwayomi, chapter, resident, jobs, suwayomi_docs
from .report import Report, active, save_report
from .single import BoardPool


class BoardTranslator(MangaTranslator):
    turn = None

    async def _dispatch_with_context(self, config, texts, ctx):
        if self.turn is None:
            return await super()._dispatch_with_context(config, texts, ctx)
        # Release the board for this page's remote call only. Model preparation,
        # postprocessing, rendering and saving all require ownership.
        with self.turn.translating():
            return await super()._dispatch_with_context(config, texts, ctx)


class BoardExecutor:
    busy = False
    engine = None
    pool = BoardPool()
    snapshot = None

    def __init__(self):
        self.residents = resident.Residents(self.pool)

    def free_executor(self):
        self.busy = False

    def ensure_engine(self):
        if self.engine is None:
            cv2.setNumThreads(1)
            self.runner = asyncio.Runner()
            self.engine = BoardTranslator({"kernel_size": 3})

    def submit_single(self, data, fn, *args, stage=None):
        return self.pool.single(data["version"], self.isolated, data, fn, args, stage)

    def isolated(self, turn, data, fn, args, stage=None):
        from ..translators import request_cache
        self.ensure_engine()
        # Keep model registries shared, but never share per-image history, hooks,
        # async clients or the runner with a page suspended on network I/O.
        worker = copy(self)
        worker.engine = engine = copy(self.engine)
        if turn is not None:
            turn.stage = stage
        engine.turn = turn
        engine._progress_hooks = list(self.engine._progress_hooks)
        engine._model_usage_timestamps = {}
        engine._saved_image_contexts = {}
        engine.all_page_translations = []
        engine._original_page_texts = []
        worker.snapshot = data
        worker.version = data["version"]
        cache = {}
        token = request_cache.set(cache)
        try:
            with asyncio.Runner() as worker.runner:
                try:
                    return fn(worker, *args)
                finally:
                    for provider in cache.values():
                        client = getattr(provider, "client", None)
                        if client is not None:
                            worker.runner.run(client.close())
        finally:
            request_cache.reset(token)

    async def translate_single(self, request, data, image, config):
        async def progress(state, finished):
            pass

        future = self.submit_single(data, BoardExecutor.run, image, config, progress)
        result = asyncio.wrap_future(future)
        try:
            # The upstream web queue normally drops disconnected waiters.
            while not future.running() and not future.done():
                await asyncio.wait([result], timeout=0.25)
                if not future.running() and not future.done() and await request.is_disconnected():
                    if future.cancel():
                        raise ConnectionError("Single-page client disconnected")
            return await result
        finally:
            if not future.done():
                future.cancel()

    def run(self, image, config, progress):
        if not 256 <= config.detector.detection_size <= 2560:
            raise ValueError("Detection size must be between 256 and 2560")
        if config.upscale.upscale_ratio:
            from .upscale import check
            check(image, config.upscale.upscaler.value, config.upscale.upscale_ratio, getattr(config, "_lab", None))
        # Single-page models may require a different core mask and DMA address space.
        self.residents.release()
        self.ensure_engine()
        engine = self.engine
        engine._is_streaming_mode = getattr(config, "_web_frontend_optimized", False)
        data = self.snapshot if self.snapshot is not None else settings.read()
        lab = getattr(config, "_lab", None)
        if lab:
            data["modes"].update(lab["modes"])
            data["_test"] = lab
        token = settings.current.set(data)
        try:
            return self.runner.run(self.process(engine, image, config, progress), context=copy_context())
        finally:
            settings.current.reset(token)

    async def process(self, engine, image, config, progress):
        from ..translators import translator_cache
        data = settings.current.get()
        if getattr(self, "version", None) != data["version"]:
            for name in settings.ENV:
                client = getattr(translator_cache.pop(name, None), "client", None)
                if client:
                    await client.close()
            self.version = data["version"]
        report = Report(image, config)
        report.settings["modes"] = data["modes"]
        provider = data["providers"].get(config.translator.translator.value)
        if provider:
            report.settings["translator"]["proxy_enabled"] = provider["proxy"]
            if "model" in provider:
                report.settings["translator"]["model"] = provider["model"]
        report.settings["kernel_size"] = engine.kernel_size
        token = active.set(report)

        async def track(state, finished):
            if not state.startswith("final_ready:"):
                if engine.turn and state in ("colorizing", "upscaling", "detection", "ocr", "textline_merge", "translating"):
                    engine.turn.checkpoint()
                report.progress(state)
                await progress(state, finished)

        engine.add_progress_hook(track)
        try:
            try:
                ctx = await engine.translate(image, config)
            except admin.StageDone as done:
                ctx = done.args[0]
            if engine._is_streaming_mode:
                folder = engine._get_image_subfolder()
                directory = RESULT_ROOT / folder
                directory.mkdir(parents=True, exist_ok=True)
                if not getattr(ctx, "use_placeholder", False):
                    ctx.result.save(directory / "final.png", format="PNG")
                source = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
                source.info.clear()
                source.save(directory / "original.png")
            ctx.report = report.finish(ctx)
            if engine._is_streaming_mode:
                save_report(directory, ctx.report)
                await progress(f"final_ready:{folder}", True)
            return ctx
        except Exception:
            logging.exception("Rockchip translation failed")
            raise
        finally:
            engine._progress_hooks.remove(track)
            active.reset(token)

    async def sent(self, image, config, sender=None):
        loop = asyncio.get_running_loop()

        async def progress(state, finished):
            if sender:
                loop.call_soon_threadsafe(sender, 1, state.encode())

        return await loop.run_in_executor(self.pool, self.run, image, config, progress)

    async def sent_stream(self, image, config, sender):
        sender(0, await self.sent(image, config, sender))

    async def sent_batch(self, images, config, batch_size):
        return [await self.sent(image, config) for image in images]


executor = BoardExecutor()
executor_instances.register(executor)
admin.mount(app, executor)
suwayomi.mount(app, executor)
chapter.mount(app, executor, RESULT_ROOT)
jobs.mount(app, executor, RESULT_ROOT)
suwayomi_docs.mount(app)


@app.on_event("shutdown")
async def close_residents():
    await asyncio.get_running_loop().run_in_executor(executor.pool, executor.residents.release)


@app.middleware("http")
async def check_requests(request, call_next):
    if (request.url.path.startswith(("/settings", "/api/settings"))
            and request.method != "GET" and request.headers.get("x-board-settings") != "1"):
        return JSONResponse({"detail": "Missing settings header"}, status_code=403)
    origin = request.headers.get("origin")
    if origin and origin != f"http://{request.headers['host']}":
        return JSONResponse({"detail": "Cross-origin request denied"}, status_code=403)
    if request.url.path.startswith(("/register", "/execute/", "/simple_execute/")):
        return JSONResponse({"detail": "Local executor only"}, status_code=404)
    if request.method == "POST" and request.url.path != "/queue-size":
        length = request.headers.get("content-length", "")
        limit = chapter.MAX_BODY if request.url.path in ("/translate/batch", "/translate/jobs/batch") else 32 * 1024**2
        if not length.isdigit() or int(length) > limit:
            return JSONResponse({"detail": f"Expected at most {limit // 1024**2} MiB"}, status_code=413)
    return await call_next(request)
