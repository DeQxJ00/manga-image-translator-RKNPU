"""Late binding for the bounded Suwayomi job queue."""
from concurrent.futures import Future
from threading import Condition

from fastapi import HTTPException

from . import settings
from .single import BLOCKED, BoardPool, PageGroup, Work


class Scheduler:
    def __init__(self, executor, workdir):
        self.executor = executor
        self.workdir = workdir
        self.pool = getattr(executor, "pool", None)
        self.changed = self.pool.changed if isinstance(self.pool, BoardPool) else Condition()
        self.pending = {}  # insertion order is the tie-breaker, even after PATCH

    def ordered(self):
        return sorted(self.pending, key=lambda job: job.priority)

    def next_job(self):
        with self.changed:
            return min(self.pending, key=lambda job: job.priority, default=None)

    def submit(self, job, data, profile):
        with self.changed:
            job.future = Future()
            job.next_batch = self.next_job
            self.pending[job] = (data, profile)
            try:
                # Submit a slot, not a fixed job. A later P0 can take the next
                # slot even when another board operation is still running.
                if isinstance(self.pool, BoardPool):
                    self.pool.enqueue(self.select)
                else:
                    group = PageGroup(self.changed)
                    group.pending.append(self.select)
                    self.pool.submit(group.drain)
            except BaseException:
                self.pending.pop(job)
                raise

    def select(self, active_version, parent=None):
        # Called under changed by the board group.
        job = self.next_job()
        if job is None:
            return None
        data, profile = self.pending[job]
        overlap = (job.kind == "single" and profile.translator in settings.CHAT
                   and hasattr(self.executor, "isolated"))
        version = job.version if overlap else None
        if active_version is not None and active_version != version:
            return BLOCKED
        del self.pending[job]
        if not job.future.set_running_or_notify_cancel():
            return None
        job.status = "running"
        job.stage = "loading"
        return Work(job.future, self.execute, (job, data, profile, overlap, parent),
                    version, job.priority)

    def execute(self, turn, job, data, profile, overlap, parent):
        args = (data, profile, self.workdir)
        if overlap:
            return self.executor.isolated(turn, data, job.execute, args,
                                          lambda value: setattr(job, "stage", value))
        return job.execute(self.executor, *args)

    def reprioritize(self, job, priority):
        with self.changed:
            if job not in self.pending:
                raise HTTPException(409, "只有排队中的任务可以修改优先级")
            job.priority = priority
            self.changed.notify_all()

    def cancel(self, job):
        with self.changed:
            if job.future is None or job.future.done():
                raise HTTPException(409, "任务已经结束")
            self.pending.pop(job, None)
            job.stop.set()
            job.status = "cancelling"
            job.future.cancel()
            self.changed.notify_all()
