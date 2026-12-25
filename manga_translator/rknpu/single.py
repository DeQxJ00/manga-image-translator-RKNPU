"""Overlap only adjacent Suwayomi single pages on the serial board queue."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from threading import Condition


class BoardPool(ThreadPoolExecutor):
    """Every ordinary submission closes the current run of single pages."""

    def __init__(self):
        super().__init__(max_workers=1, thread_name_prefix="rockchip")
        self.changed = Condition()
        self.tail = None

    def submit(self, fn, /, *args, **kwargs):
        with self.changed:
            self.tail = None
            return super().submit(fn, *args, **kwargs)

    def single(self, version, fn, *args):
        future = Future()
        with self.changed:
            if self.tail is None or self.tail.version != version:
                group = _Group(self, version)
                super().submit(group.drain)
                self.tail = group
            self.tail.pending.append((future, fn, args))
            self.changed.notify_all()
        return future


class _Group:
    """Reserve the board until this contiguous run drains. Only HTTP may overlap."""

    def __init__(self, pool, version):
        self.pool = pool
        self.version = version
        self.pending = deque()
        self.active = 0
        self.owner = None
        self.ready = deque()
        self.paused = False

    def drain(self):
        with ThreadPoolExecutor(2, thread_name_prefix="single") as workers:
            with self.pool.changed:
                while True:
                    if not self.pending and not self.active:
                        if self.pool.tail is self:
                            self.pool.tail = None
                        return
                    if (self.pending and self.active < 2 and self.owner is None
                            and not self.ready and not self.paused):
                        future, fn, args = self.pending.popleft()
                        if not future.set_running_or_notify_cancel():
                            continue
                        self.active += 1
                        self.owner = _Turn(self)
                        workers.submit(self.execute, self.owner, future, fn, args)
                    else:
                        self.pool.changed.wait()

    def execute(self, turn, future, fn, args):
        try:
            future.set_result(fn(turn, *args))
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            with self.pool.changed:
                self.owner = None
                self.active -= 1
                self.pool.changed.notify_all()


class _Turn:
    def __init__(self, group):
        self.group = group
        self.stage = None

    @contextmanager
    def translating(self):
        group = self.group
        with group.pool.changed:
            group.owner = None
            group.pool.changed.notify_all()
        try:
            yield
        finally:
            with group.pool.changed:
                group.ready.append(self)
                if self.stage and group.owner is not None:
                    self.stage("waiting_render")
                group.pool.changed.wait_for(lambda: group.owner is None and group.ready[0] is self)
                group.ready.popleft()
                group.owner = self

    def checkpoint(self):
        group = self.group
        with group.pool.changed:
            if group.ready:
                if self.stage:
                    self.stage("paused")
                group.paused = True
                group.owner = None
                group.pool.changed.notify_all()
                group.pool.changed.wait_for(lambda: group.owner is None and not group.ready)
                group.paused = False
                group.owner = self
