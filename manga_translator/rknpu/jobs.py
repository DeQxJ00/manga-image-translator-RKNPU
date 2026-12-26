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
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from . import chapter, settings
from .suwayomi import ColorizerForm, png, single_result, translation_profile
from .web import validate
from .scheduler import Scheduler


class PriorityUpdate(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    priority: int = Field(ge=0, le=3)


class Job:
    def __init__(self, kind, pages, workdir):
        self.id = uuid.uuid4().hex
        self.kind = kind
        self.created = time.monotonic()
        self.done = None
        self.status = self.stage = "queued"
        self.completed = 0
        self.priority = 3
        self.colorizer = "none"
        self.scheduler = self.spill = self.remote = None
        self.stop = threading.Event()
        self.output = None
        self.preview = None
        self.guard = threading.Lock()
        self.sizes = [len(p) for p in pages]
        self.source = tempfile.TemporaryFile(dir=workdir)
        try:
            self.source.writelines(pages)
            self.source.seek(0)
        except BaseException:
            self.source.close()
            raise

    @property
    def translating(self):
        return self.remote is not None and not self.remote.done()

    def set_preempted(self, paused):
        # Called under the scheduler lock. Cancellation wins over resumption.
        if not self.stop.is_set():
            self.status = "paused" if paused else "running"

    def update(self, stage, completed=None):
        if self.stop.is_set():
            raise CancelledError()
        self.stage = stage
        if completed is not None:
            self.completed = completed
        if self.kind == "batch" and self.scheduler and stage in (
                "preparing", "translating", "compositing", "repairing"):
            self.scheduler.interrupt(self)
            if self.stop.is_set():
                raise CancelledError()

    def preview_group(self, profile, lanes):
        if (self.kind != "batch" or self.colorizer != profile.colorizer
                or self.version != settings.current.get().get("version", 0)):
            return None
        with self.guard:
            if self.stop.is_set() or self.source.closed or self.preview is not None:
                return None
            reader = os.fdopen(os.dup(self.source.fileno()), "rb")
        # pread leaves the queued job's file offset intact.
        with reader:
            pages, offset = [], 0
            for n in self.sizes[:self.limit]:
                pages.append(os.pread(reader.fileno(), n, offset))
                offset += n
        if lanes:
            sizes = []
            for raw in pages:
                with Image.open(io.BytesIO(raw)) as im:
                    sizes.append(im.size)
            if not chapter.resident.eligible(profile, sizes, warm=True):
                return None
        return chapter.Group(0, pages)

    def save_preview(self, group, cache, parallel):
        with self.guard:
            if self.stop.is_set() or self.status != "queued":
                return
            cache.flush()
            self.preview = (group.jobs, group.source, os.fdopen(os.dup(cache.fileno()), "r+b"), parallel)
            self.stage = "prefetched"

    def take_preview(self, group, parallel):
        if self.preview is None:
            return None
        jobs, source, cache, mode = self.preview
        self.preview = None
        if mode != parallel:
            cache.close()
            return None
        group.jobs, group.source = jobs, source
        cache.seek(0, os.SEEK_END)
        return cache

    def execute(self, executor, data, profile, workdir):
        self.update("loading")
        pages = [self.source.read(n) for n in self.sizes]
        self.source.close()
        if self.kind == "batch":
            batch = chapter.active_batch.set(self)
            token = chapter.progress.set(self.update)
            try:
                self.output, *_ = chapter.run(executor, pages, data, profile, workdir)
            finally:
                self.remote = self.spill = None
                chapter.active_batch.reset(batch)
                chapter.progress.reset(token)
            self.mime, self.name = "application/zip", "chapter.zip"
        else:
            image = Image.open(io.BytesIO(pages[0]))

            async def track(state, finished):
                self.update(state.split(":", 1)[0])

            ctx = executor.run(image, profile.translation(image.size), track)
            self.update("saving")
            self.output = tempfile.TemporaryFile(dir=workdir)
            status, output = single_result(ctx, profile)
            if output is not None:
                self.output.write(png(output))
                self.mime, self.name = "image/png", status + ".png"
            else:
                self.output.write(pages[0])
                self.mime = Image.MIME[image.format]
                self.name = "original." + image.format.lower()
            self.output.seek(0)
        self.completed = len(pages)

    def close(self):
        with self.guard:
            self.source.close()
            if self.preview:
                self.preview[2].close()
                self.preview = None
        if self.output is not None:
            self.output.close()


def mount(app, executor, workdir):
    records = {}
    queue = Scheduler(executor, workdir)
    slots = asyncio.Semaphore(11)

    def find(id):
        if id not in records:
            raise HTTPException(404, "任务不存在或已过期")
        return records[id]

    def describe(job):
        with queue.changed:
            position = queue.ordered().index(job) + 1 if job in queue.pending else 0
            return dict(id=job.id, kind=job.kind, status=job.status, stage=job.stage,
                        pages_completed=job.completed, pages_total=len(job.sizes),
                        priority=job.priority, preempted=job.status == "paused",
                        queue_position=position,
                        elapsed_seconds=round((job.done or time.monotonic()) - job.created, 2))

    def discard(id):
        job = records.pop(id, None)
        if job:
            job.close()

    def finish(job, future):
        slots.release()
        job.scheduler = job.next_batch = None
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

    async def submit(kind, files, priority, colorizer, archive=None, limit=None):
        if slots.locked():
            raise HTTPException(429, "异步任务队列已满")
        await slots.acquire()
        job = None
        try:
            data = settings.read()
            profile = translation_profile(data, colorizer)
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
            job.version = data.get("version", 0)
            job.limit = profile.batch_limit
            job.priority = priority
            job.colorizer = profile.colorizer
            loop = asyncio.get_running_loop()
            queue.submit(job, data, profile)
        except BaseException:
            slots.release()
            if job:
                job.close()
            raise
        records[job.id] = job
        job.future.add_done_callback(lambda f: loop.call_soon_threadsafe(finish, job, f))
        return describe(job)

    @app.post("/translate/jobs/single", status_code=202)
    async def single(image: UploadFile, priority: int = Form(3, ge=0, le=3),
                     colorizer: ColorizerForm = None):
        return await submit("single", [image], priority, colorizer)

    @app.post("/translate/jobs/batch", status_code=202)
    async def batch(images: list[UploadFile] | None = None, archive: UploadFile | None = None,
                    batch_limit: int | None = Form(None, ge=1), priority: int = Form(3, ge=0, le=3),
                    colorizer: ColorizerForm = None):
        if bool(images) == bool(archive):
            raise HTTPException(422, "请选择 images 或 archive 其中一种")
        return await submit("batch", images, priority, colorizer, archive, batch_limit)

    @app.get("/translate/jobs")
    async def listing():
        return [describe(job) for job in reversed(records.values())]

    @app.get("/translate/jobs/{id}")
    async def detail(id: str):
        return describe(find(id))

    @app.patch("/translate/jobs/{id}/priority")
    async def change_priority(id: str, body: PriorityUpdate):
        job = find(id)
        with queue.changed:
            queue.reprioritize(job, body.priority)
            return describe(job)

    @app.post("/translate/jobs/{id}/cancel")
    async def cancel(id: str):
        job = find(id)
        queue.cancel(job)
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
