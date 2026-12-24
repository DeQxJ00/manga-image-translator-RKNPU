"""Short-lived asynchronous translations on the board's serial executor."""
import asyncio
import io
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import CancelledError

from fastapi import Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image
from starlette.background import BackgroundTask

from . import chapter, settings
from .suwayomi import Profile, png
from .web import validate


class Job:
    def __init__(self, kind, pages, workdir):
        self.id = uuid.uuid4().hex
        self.kind = kind
        self.created = time.monotonic()
        self.done = None
        self.status = self.stage = "queued"
        self.completed = 0
        self.stop = threading.Event()
        self.output = None
        self.sizes = [len(p) for p in pages]
        self.source = tempfile.TemporaryFile(dir=workdir)
        try:
            self.source.writelines(pages)
            self.source.seek(0)
        except BaseException:
            self.source.close()
            raise

    def update(self, stage, completed=None):
        if self.stop.is_set():
            raise CancelledError()
        self.stage = stage
        if completed is not None:
            self.completed = completed

    def execute(self, executor, data, profile, workdir):
        self.status = "running"
        self.update("loading")
        pages = [self.source.read(n) for n in self.sizes]
        self.source.close()
        if self.kind == "batch":
            token = chapter.progress.set(self.update)
            try:
                self.output, *_ = chapter.run(executor, pages, data, profile, workdir)
            finally:
                chapter.progress.reset(token)
            self.mime, self.name = "application/zip", "chapter.zip"
        else:
            image = Image.open(io.BytesIO(pages[0]))

            async def track(state, finished):
                self.update(state.split(":", 1)[0])

            ctx = executor.run(image, profile.translation(image.size), track)
            self.update("saving")
            self.output = tempfile.TemporaryFile(dir=workdir)
            if any((r.translation or "").strip() and r.translation.strip() != r.text.strip()
                   for r in ctx.text_regions or []):
                self.output.write(png(ctx.result))
                self.mime, self.name = "image/png", "translated.png"
            else:
                self.output.write(pages[0])
                self.mime = Image.MIME[image.format]
                self.name = "original." + image.format.lower()
            self.output.seek(0)
        self.completed = len(pages)

    def close(self):
        self.source.close()
        if self.output is not None:
            self.output.close()


def mount(app, executor, workdir):
    records = {}
    slots = asyncio.Semaphore(11)

    def find(id):
        if id not in records:
            raise HTTPException(404, "任务不存在或已过期")
        return records[id]

    def describe(job):
        position = 0
        if job.status == "queued":
            for item in records.values():
                position += int(item.status == "queued")
                if item is job:
                    break
        return dict(id=job.id, kind=job.kind, status=job.status, stage=job.stage,
                    pages_completed=job.completed, pages_total=len(job.sizes),
                    queue_position=position,
                    elapsed_seconds=round((job.done or time.monotonic()) - job.created, 2))

    def discard(id):
        job = records.pop(id, None)
        if job:
            job.close()

    def finish(job, future):
        slots.release()
        job.source.close()
        if future.cancelled() or job.stop.is_set():
            job.status = "cancelled"
        elif future.exception():
            job.status = "failed"
            chapter.LOG.warning("Job %s failed (%s)", job.id, type(future.exception()).__name__)
        else:
            job.status = "completed"
        if job.status != "completed":
            job.close()
        job.future = None  # Release failed worker tracebacks and input buffers.
        job.stage = job.status
        job.done = time.monotonic()
        asyncio.get_running_loop().call_later(3600, discard, job.id)

    async def submit(kind, files, archive=None, limit=None):
        if slots.locked():
            raise HTTPException(429, "异步任务队列已满")
        await slots.acquire()
        job = None
        try:
            data = settings.read()
            profile = Profile(**data.get("suwayomi", {}))
            if not settings.configured(data, profile.translator) or (
                    kind == "batch" and profile.translator not in settings.CHAT):
                raise HTTPException(422, "请先配置兼容的翻译服务")
            if limit:
                profile.batch_limit = min(profile.batch_limit, limit)
            if archive:
                pages = await asyncio.to_thread(chapter.unpack, await archive.read())
            else:
                pages = [await f.read() for f in files]

            def prepare():
                for page in pages:
                    validate(page, chapter=kind == "batch")
                return Job(kind, pages, workdir)

            job = await asyncio.to_thread(prepare)
            loop = asyncio.get_running_loop()
            job.future = executor.pool.submit(job.execute, executor, data, profile, workdir)
        except BaseException:
            slots.release()
            if job:
                job.close()
            raise
        records[job.id] = job
        job.future.add_done_callback(lambda f: loop.call_soon_threadsafe(finish, job, f))
        return describe(job)

    @app.post("/translate/jobs/single", status_code=202)
    async def single(image: UploadFile):
        return await submit("single", [image])

    @app.post("/translate/jobs/batch", status_code=202)
    async def batch(images: list[UploadFile] | None = None, archive: UploadFile | None = None,
                    batch_limit: int | None = Form(None, ge=1)):
        if bool(images) == bool(archive):
            raise HTTPException(422, "请选择 images 或 archive 其中一种")
        return await submit("batch", images, archive, batch_limit)

    @app.get("/translate/jobs")
    async def listing():
        return [describe(job) for job in reversed(records.values())]

    @app.get("/translate/jobs/{id}")
    async def detail(id: str):
        return describe(find(id))

    @app.post("/translate/jobs/{id}/cancel")
    async def cancel(id: str):
        job = find(id)
        if job.future is None or job.future.done():
            raise HTTPException(409, "任务已经结束")
        job.stop.set()
        job.status = "cancelling"
        job.future.cancel()
        return describe(job)

    @app.delete("/translate/jobs/{id}")
    async def delete(id: str):
        if find(id).done is None:
            raise HTTPException(409, "请先取消任务")
        discard(id)
        return {"deleted": True}

    @app.get("/translate/jobs/{id}/result")
    async def result(id: str):
        job = find(id)
        if job.status != "completed":
            raise HTTPException(409, "任务没有可下载的结果")
        # Independent read position, even during simultaneous downloads or expiry.
        handle = os.fdopen(os.dup(job.output.fileno()), "rb")

        def chunks():
            offset = 0
            while block := os.pread(handle.fileno(), 262144, offset):
                offset += len(block)
                yield block

        return StreamingResponse(chunks(), media_type=job.mime, background=BackgroundTask(handle.close),
                                 headers={"Cache-Control": "no-store",
                                          "Content-Disposition": f'attachment; filename="{job.name}"'})
