"""Chapter RKNN residency. All lifecycle operations run on the board's serial executor."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar, copy_context
import logging
from pathlib import Path
from threading import Timer

from .runtime import Session, page_core, sessions

LOG = logging.getLogger("uvicorn.error")
IDLE_SECONDS = 60
# Load large contiguous detector allocations first. Each worker has private handles.
MODELS = (
    ("default_1536x2048", (2048, 1536, 3), 2),
    ("ctc_640x48", (48, 640, 3), 1),
    ("aot", (256, 256, 4), 1),
    ("ctc_768x48", (48, 768, 3), 1),
)
current = ContextVar("page_workers", default=None)


class Residents:
    def __init__(self, pool):
        self.pool = pool
        self.generation = 0
        self.timer = None
        self.stack = ExitStack()
        self.models = {}
        self.workers = []

    def release(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        self.generation += 1
        n = len(self.models)
        self.models.clear()
        self.workers.clear()
        self.stack.close()
        if n:
            LOG.info("Released %d chapter RKNN sessions", n)

    def expire(self, generation):
        if generation == self.generation:
            self.release()

    def enqueue(self, generation):
        try:
            self.pool.submit(self.expire, generation)
        except RuntimeError:
            pass  # executor shutdown

    @contextmanager
    def task(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        self.generation += 1
        try:
            yield
        except BaseException:
            self.release()
            raise
        finally:
            if self.models:
                self.timer = Timer(IDLE_SECONDS, self.enqueue, (self.generation,))
                self.timer.daemon = True
                self.timer.start()
                LOG.info("Chapter RKNN idle timer armed for %ds", IDLE_SECONDS)

    def warm(self, scale):
        specs = list(MODELS)
        if scale:
            specs.insert(1, ("upscale/cunet", (132, 132, 3), 1))
        previous = len(self.models)
        try:
            for name, shape, count in specs:
                for mask in (1, 2, 4):
                    key = (name, shape, count, mask)
                    if key not in self.models:
                        model = Session(name, shape, outputs=count, core=mask)
                        self.models[key] = self.stack.enter_context(model)
            if not self.workers:
                for i in range(3):
                    worker = ThreadPoolExecutor(1, thread_name_prefix=f"page-{i}")
                    self.workers.append(self.stack.enter_context(worker))
        except Exception:
            self.release()
            raise
        LOG.info("Chapter RKNN resident=%d reused=%d", len(self.models), previous)

    def resume(self, scale):
        try:
            self.warm(scale)
        except (OSError, RuntimeError) as exc:
            # warm() releases partial allocations. Keep the same per-page
            # contexts, but run them one at a time with temporary RKNN handles.
            LOG.warning("Resuming chapter on one NPU lane (%s)", type(exc).__name__)

    def dispatch(self, jobs, offset, operation):
        width = len(self.workers) or 1

        def worker(i):
            import torch
            torch.set_num_threads(1)
            page_core.set(1 << i)
            sessions.set(self.models)

            async def run():
                for j in range((i - offset) % width, len(jobs), width):
                    await operation(jobs[j])
            asyncio.run(run())

        if not self.workers:
            with ThreadPoolExecutor(1) as pool:
                pool.submit(copy_context().run, worker, 0).result()
            return

        futures = []
        try:
            for i, pool in enumerate(self.workers):
                futures.append(pool.submit(copy_context().run, worker, i))
        finally:
            # Drain all lanes, including on partial submission or inference errors.
            from concurrent.futures import wait
            wait(futures)
        for f in futures:
            f.result()


def eligible(profile, sizes, warm=False):
    # MC2 uses the shared colorization stage before upscaling. Keep it
    # out of the three resident detector lanes and their memory budget.
    if not (profile.page_parallel and profile.colorizer == "none"
            and (warm or min(len(sizes), profile.batch_limit) >= 3)
            and profile.detector == "default" and profile.detection_size == 1536
            and profile.ocr == "48px_ctc" and profile.inpainter == "default"
            and profile.pre_scale in ("off", "waifu2x")):
        return False
    # Keep untested resolutions, other models and low memory deployments on the serial path.
    pixels = []
    for w, h in sizes:
        scale = 2 if profile.pre_scale == "waifu2x" and profile.matches_size(w, h, pre=True) else 1
        if w > h or h > w * 2 or h * scale > 2048 or w * scale > 1536:
            return False
        pixels.append(w * h * scale**2)
    if sum(sorted(pixels, reverse=True)[:profile.batch_limit]) > 48_000_000:
        return False
    try:
        cap = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        return cap == "max" or int(cap) >= 7 * 1024**3
    except (OSError, ValueError):
        return False
