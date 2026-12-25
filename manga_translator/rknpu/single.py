"""Serialize board work. Only compatible single pages can overlap remote I/O."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition


@dataclass
class Work:
    future: Future
    fn: object
    args: tuple
    version: int | None  # None reserves the whole board, including HTTP waits.
    priority: int = 3


# A selector returns None for a cancelled/empty slot, or BLOCKED when it
# must wait for the previous page. Selection and starting a job share one lock.
BLOCKED = object()


class BoardPool(ThreadPoolExecutor):
    def __init__(self):
        super().__init__(max_workers=1, thread_name_prefix="rockchip")
        self.changed = Condition()
        self.tail = None

    def submit(self, fn, /, *args, **kwargs):
        with self.changed:
            self.tail = None
            return super().submit(fn, *args, **kwargs)

    def enqueue(self, select):
        with self.changed:
            if self.tail is None:
                group = PageGroup(self.changed)
                super().submit(group.drain, self)
                self.tail = group
            self.tail.pending.append(select)
            self.changed.notify_all()

    def single(self, version, fn, *args):
        future = Future()

        def select(active_version):
            if active_version is not None and version != active_version:
                return BLOCKED
            if future.set_running_or_notify_cancel():
                return Work(future, fn, args, version)

        self.enqueue(select)
        return future


class PageGroup:
    """One board owner, at most two in-flight pages. All transitions hold changed."""

    def __init__(self, changed):
        self.changed = changed
        self.pending = deque()
        self.active = 0
        self.version = None
        self.owner = None
        self.ready = []
        self.paused = False

    def drain(self, pool=None):
        with ThreadPoolExecutor(2, thread_name_prefix="page") as workers:
            with self.changed:
                while True:
                    if not self.pending and not self.active:
                        if pool is not None and pool.tail is self:
                            pool.tail = None
                        return
                    if (self.pending and self.active < 2 and self.owner is None
                            and not self.ready and not self.paused):
                        work = self.pending[0](self.version if self.active else None)
                        if work is BLOCKED:
                            self.changed.wait()
                            continue
                        self.pending.popleft()
                        if work is None:
                            continue
                        self.version = work.version
                        self.active += 1
                        self.owner = _Turn(self, work.priority)
                        workers.submit(self.execute, self.owner, work)
                    else:
                        self.changed.wait()

    def execute(self, turn, work):
        try:
            work.future.set_result(work.fn(turn, *work.args))
        except BaseException as exc:
            work.future.set_exception(exc)
        finally:
            with self.changed:
                self.owner = None
                self.active -= 1
                self.changed.notify_all()


class _Turn:
    def __init__(self, group, priority):
        self.group = group
        self.priority = priority
        self.stage = self.preempt = None

    @contextmanager
    def translating(self):
        group = self.group
        with group.changed:
            group.owner = None
            group.changed.notify_all()
        try:
            yield
        finally:
            with group.changed:
                group.ready.append(self)
                group.ready.sort(key=lambda turn: turn.priority)
                if self.stage and group.owner is not None:
                    self.stage("waiting_render")
                group.changed.wait_for(lambda: group.owner is None and group.ready[0] is self)
                group.ready.pop(0)
                group.owner = self

    def checkpoint(self):
        group = self.group
        with group.changed:
            if group.ready and group.ready[0].priority <= self.priority:
                # Preserve the stage on priority preemption. Equal-priority
                # pages retain the existing short handoff indication.
                preempt = self.preempt if group.ready[0].priority < self.priority else None
                if preempt:
                    preempt(True)
                elif self.stage:
                    self.stage("paused")
                group.paused = True
                group.owner = None
                group.changed.notify_all()
                group.changed.wait_for(lambda: group.owner is None and not group.ready)
                group.paused = False
                group.owner = self
                if preempt:
                    preempt(False)
