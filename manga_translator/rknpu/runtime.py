"""Small RKNN C API adapter for the fixed-shape image and diffusion models."""
import ctypes as c
import os
from time import perf_counter
from .report import record
from .settings import cores, mode
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context

page_core = ContextVar("page_core", default=None)
sessions = ContextVar("resident_sessions", default=None)


def distribute(name, jobs, worker):
    """One private RKNN context per worker, disjoint ordered job subsets."""
    if not jobs:
        return
    if page_core.get() is not None:
        worker(page_core.get(), jobs)
        return
    masks = cores(name, len(jobs))
    if len(masks) == 1:
        worker(masks[0], jobs)
        return
    with ThreadPoolExecutor(len(masks)) as pool:
        tasks = [pool.submit(copy_context().run, worker, mask, jobs[i::len(masks)])
                 for i, mask in enumerate(masks)]
        for task in tasks:
            task.result()

from pathlib import Path

import numpy as np


class Input(c.Structure):
    _fields_ = [("index", c.c_uint32), ("buf", c.c_void_p), ("size", c.c_uint32),
                ("pass_through", c.c_uint8), ("type", c.c_int), ("fmt", c.c_int)]


class Output(c.Structure):
    _fields_ = [("want_float", c.c_uint8), ("is_prealloc", c.c_uint8),
                ("index", c.c_uint32), ("buf", c.c_void_p), ("size", c.c_uint32)]


def models():
    return Path(os.environ.get("MANGA_RKNPU_MODELS", "models/rknpu"))


def library():
    lib = c.CDLL(os.environ.get("RKNN_LIB", "librknnrt.so"))
    ctx = c.c_uint64
    lib.rknn_init.argtypes = [c.POINTER(ctx), c.c_char_p, c.c_uint32, c.c_uint32, c.c_void_p]
    lib.rknn_set_core_mask.argtypes = [ctx, c.c_int]
    lib.rknn_inputs_set.argtypes = [ctx, c.c_uint32, c.POINTER(Input)]
    lib.rknn_query.argtypes = [ctx, c.c_int, c.c_void_p, c.c_uint32]
    lib.rknn_run.argtypes = [ctx, c.c_void_p]
    lib.rknn_outputs_get.argtypes = [ctx, c.c_uint32, c.POINTER(Output), c.c_void_p]
    lib.rknn_outputs_release.argtypes = [ctx, c.c_uint32, c.POINTER(Output)]
    lib.rknn_destroy.argtypes = [ctx]
    return lib


class Session:
    """Own one context per inference batch. Do not share contexts across threads."""

    def __init__(self, name, shape, outputs=1, *, core=None):
        self.name = name
        self.core = core
        self.path = models() / (name + ".rknn")
        self.shape = shape
        self.count = outputs
        self.ctx = c.c_uint64()

    def _check(self, code, operation):
        if code:
            raise RuntimeError(f"{self.path}: {operation} failed (RKNN {code})")

    def __enter__(self):
        mask = self.core or int(os.environ.get("MANGA_RKNPU_CORE", "1"))
        selected = mode(self.name)
        if selected:
            mask = self.core or (7 if selected in ("fused", "cpu") else 1)
        if self.name == "paddle" and mask == 7:
            raise ValueError("PaddleOCR cannot use fused mode")
        self.mask = mask
        if mask not in (1, 2, 4, 7):
            raise ValueError("MANGA_RKNPU_CORE must be 1, 2, 4 or 7")
        cache = sessions.get()
        self.borrowed = False
        if cache is not None:
            model = cache.get((self.name, self.shape, self.count, mask))
            if model is not None:
                self.borrowed = True
                return model
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.lib = library()
        self._check(self.lib.rknn_init(c.byref(self.ctx), os.fsencode(self.path), 0, 0, None), "init")
        try:
            self._check(self.lib.rknn_set_core_mask(self.ctx, mask), "set_core_mask")
        except Exception:
            self.lib.rknn_destroy(self.ctx)
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.borrowed:
            return
        code = self.lib.rknn_destroy(self.ctx)
        self.ctx = c.c_uint64()
        if exc_type is None:
            self._check(code, "destroy")

    def run(self, image, *, uint8=False):
        if image.shape != self.shape:
            raise ValueError(f"{self.path}: expected {self.shape}, got {image.shape}")
        array = np.ascontiguousarray(image, dtype=np.uint8 if uint8 else np.float32)
        # RKNN_TENSOR_FLOAT32 = 0, RKNN_TENSOR_NHWC = 1
        inp = Input(0, array.ctypes.data, array.nbytes, 0, 3 if uint8 else 0, 1)
        return self._execute(c.byref(inp), 1)

    def run_tensors(self, *values):
        """UNet and CLIP use a mix of NCHW, NHWC and flat inputs."""
        buffers = []
        inputs = (Input * len(values))()
        for index, value in enumerate(values):
            # rknn_tensor_attr begins with index, rank, dims[16], name[256],
            # n_elems, size and fmt (32-bit word 84).
            attr = (c.c_uint32 * 160)()
            attr[0] = index
            self._check(self.lib.rknn_query(self.ctx, 1, c.byref(attr), c.sizeof(attr)), "input attribute")
            shape = tuple(attr[2:2 + attr[1]])
            fmt = attr[84]
            if value.ndim == 4 and fmt == 1:
                value = value.transpose(0, 2, 3, 1)
            if value.shape != shape:
                raise ValueError(f"{self.path} input {index}: expected {shape}, got {value.shape}")
            array = np.ascontiguousarray(value, np.float32)
            buffers.append(array)
            inputs[index] = Input(index, array.ctypes.data, array.nbytes, 0, 0, fmt)
        return self._execute(inputs, len(values))

    def _execute(self, inputs, count):
        start = perf_counter()
        out = (Output * self.count)(*(Output(1, 0, i, None, 0) for i in range(self.count)))
        self._check(self.lib.rknn_inputs_set(self.ctx, count, inputs), "inputs_set")
        self._check(self.lib.rknn_run(self.ctx, None), "run")
        self._check(self.lib.rknn_outputs_get(self.ctx, self.count, out, None), "outputs_get")
        try:
            record(self.name, "NPU", perf_counter() - start, self.mask)
            return [np.ctypeslib.as_array(c.cast(o.buf, c.POINTER(c.c_float)),
                                          shape=(o.size // 4,)).copy() for o in out]
        finally:
            self._check(self.lib.rknn_outputs_release(self.ctx, self.count, out), "outputs_release")
