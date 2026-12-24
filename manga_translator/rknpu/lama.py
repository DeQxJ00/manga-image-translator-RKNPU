"""LaMa 256px RKNN adapters. Images are RGB, positive mask pixels are holes."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os

import cv2
import numpy as np

from .runtime import Session
from .settings import cores as selected_cores, current

WEIGHTS = {"mpe": "packed256", "large": "balanced256"}


def geometry(mask):
    known = (~mask).astype(np.uint8)
    position = np.zeros_like(known)
    direction = np.zeros((*known.shape, 4), np.uint8)
    if not known.any():
        return position, direction
    kernels = []
    for y, x in ((0, 0), (1, 0), (0, 1), (1, 1)):
        kernel = np.zeros((3, 3), np.uint8)
        kernel[y:y+2, x:x+2] = 1
        kernels.append(kernel)
    step = 0
    while not known.all():
        step += 1
        expanded = cv2.dilate(known, None, borderType=cv2.BORDER_REFLECT_101)
        position[expanded != known] = min(step, 127)
        for index, kernel in enumerate(kernels):
            direction[:, :, index] |= cv2.dilate(known, kernel, borderType=cv2.BORDER_REFLECT_101) - known
        known = expanded
    return position, direction


def repair(image, mask, variant):
    selected = mask > 0
    result = image.copy()
    if not selected.any():
        return result
    src = cv2.copyMakeBorder(image, 32, 256, 32, 256, cv2.BORDER_REFLECT)
    padded = np.pad(selected, ((32, 256), (32, 256)))
    h, w = selected.shape
    jobs = [(i, j) for i in range(0, h, 192) for j in range(0, w, 192)
            if selected[i:i+192, j:j+192].any()]
    cores = [1, 2, 4][:len(jobs)] if os.getenv("RKNPU_LAMA_CORES") == "3" else [None]

    if current.get():
        cores = selected_cores(WEIGHTS[variant], len(jobs))

    def worker(index):
        shape = (256, 256, 9 if variant == "mpe" else 4)
        with Session(WEIGHTS[variant], shape, core=cores[index]) as session:
            for i, j in jobs[index::len(cores)]:
                rgb = src[i:i+256, j:j+256].astype(np.float32) / 255
                holes = padded[i:i+256, j:j+256]
                parts = [rgb * ~holes[..., None], holes[..., None]]
                if variant == "mpe":
                    pos, directions = geometry(holes)
                    parts.extend([pos[..., None], directions])
                inputs = np.concatenate(parts, axis=2)
                if variant == "large":
                    inputs /= 128
                y = session.run(inputs)[0].reshape(3, 256, 256)
                if not np.isfinite(y).all():
                    raise ValueError("Invalid LaMa output")
                if variant == "large":
                    y = 1 / (1 + np.exp(-np.clip(y * 128, -50, 50)))
                restored = np.clip(y.transpose(1, 2, 0) * 255 + 0.5, 0, 255).astype(np.uint8)
                region = result[i:i+192, j:j+192]
                a, b = region.shape[:2]
                keep = selected[i:i+a, j:j+b]
                region[keep] = restored[32:32+a, 32:32+b][keep]

    if len(cores) == 1:
        worker(0)
    else:
        with ThreadPoolExecutor(len(cores)) as pool:
            tasks = [pool.submit(copy_context().run, worker, i) for i in range(len(cores))]
            for task in tasks:
                task.result()
    return result
