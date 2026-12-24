"""RGB image adapters. Models use float32 NHWC input and NCHW output."""
import cv2
import numpy as np

from .runtime import Session, distribute


def _sections(length, tile):
    """Crop overlap at its midpoint so each output pixel is written once."""
    count = 1 + max(0, (length - tile + tile - 129) // (tile - 128))
    starts = np.linspace(0, max(0, length - tile), count, dtype=int)
    edges = [0] + [(a + b + tile) // 2 for a, b in zip(starts, starts[1:])] + [length]
    return zip(starts, edges, edges[1:])


def _tiled_maps(image, model, shape, ctd=False):
    h, w = image.shape[:2]
    th, tw = shape
    db = np.empty((2, h, w), np.float32)
    step = 1 if ctd else 2
    mask = np.empty((1, h // step, w // step), np.float32)
    jobs = [(y, top, bottom, x, left, right) for y, top, bottom in _sections(h, th)
            for x, left, right in _sections(w, tw)]

    def worker(core, subset):
        from contextlib import nullcontext
        manager = Session(model, (th, tw, 3), outputs=3 if ctd else 2, core=core) if isinstance(model, str) else nullcontext(model)
        with manager as runner:
            for y, top, bottom, x, left, right in subset:
                tile = image[y:y+th, x:x+tw]
                if tile.shape[:2] != shape:
                    tile = cv2.copyMakeBorder(tile, 0, th-tile.shape[0], 0, tw-tile.shape[1],
                                              cv2.BORDER_CONSTANT, value=(114,)*3 if ctd else (0,)*3)
                pixels = tile.astype(np.float32)
                if ctd:
                    _, m, lines = runner.run(pixels / 255)
                else:
                    lines, m = runner.run(pixels / 127.5 - 1)
                db[:, top:bottom, left:right] = lines.reshape(2, th, tw)[:, top-y:bottom-y, left-x:right-x]
                a, b, c, d = top//step, bottom//step, left//step, right//step
                mask[:, a:b, c:d] = m.reshape(1, th//step, tw//step)[:, a-y//step:b-y//step, c-x//step:d-x//step]
    distribute(model if isinstance(model, str) else "ctd", jobs, worker)
    return db, mask


def detect_batch(batch):
    from .runtime import models
    h, w = batch[0].shape[:2]
    th, tw = (2048, 1536) if h >= w else (1536, 2048)
    if not (models() / f"default_{tw}x{th}.rknn").is_file():
        th, tw = tw, th
    maps, masks = [], []
    for image in batch:
        db, mask = _tiled_maps(image, f"default_{tw}x{th}", (th, tw))
        maps.append(1 / (1 + np.exp(-db.clip(-80, 80))))
        masks.append(mask)
    return np.stack(maps), np.stack(masks)


def ctd_mask(image):
    """Standalone mask only. CTD text boxes require separate postprocessing."""
    h, w = image.shape[:2]
    scale = 1024 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    canvas = np.full((1024, 1024, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(image, (nw, nh))
    with Session("ctd", canvas.shape, outputs=3) as model:
        pred = model.run(canvas.astype(np.float32) / 255)[1].reshape(1024, 1024)
    mask = cv2.resize(pred[:nh, :nw], (w, h)) > 0.5
    return cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255


def inpaint(image, mask):
    h, w = image.shape[:2]
    if mask.shape != (h, w):
        raise ValueError("AOT expects a single-channel mask matching the image size")
    result = image.copy()
    if not mask.any():
        return result
    # A 32-pixel context border on each side leaves a 192-pixel valid tile.
    step, edge, size = 192, 32, 256
    padded = cv2.copyMakeBorder(image, edge, size, edge, size, cv2.BORDER_REFLECT)
    selection = mask > 0
    padded_mask = np.pad(selection, ((edge, size), (edge, size)))
    jobs = [(y, x) for y in range(0, h, step) for x in range(0, w, step)
            if selection[y:y+step, x:x+step].any()]

    def worker(core, subset):
        with Session("aot", (size, size, 4), core=core) as model:
            for y, x in subset:
                selected = selection[y:y+step, x:x+step]
                if not selected.any():
                    continue
                tile = padded[y:y+size, x:x+size].astype(np.float32) / 127.5 - 1
                hole = padded_mask[y:y+size, x:x+size, None]
                inputs = np.concatenate((hole, tile * ~hole), axis=2)
                rgb = model.run(inputs)[0].reshape(3, size, size).transpose(1, 2, 0)
                restored = np.clip(np.rint((rgb + 1) * 127.5), 0, 255).astype(np.uint8)
                a, b = selected.shape
                region = result[y:y+step, x:x+step]
                region[selected] = restored[edge:edge+a, edge:edge+b][selected]
    distribute("aot", jobs, worker)
    return result
