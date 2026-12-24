"""Rockchip SD inpainting. The 26 fixed-shape UNet blocks run sequentially."""
import csv
from functools import lru_cache
from time import perf_counter
from . import settings, report
from contextlib import ExitStack
import json
import logging

import cv2
import numpy as np
import regex
import torch
from torch import nn

from .runtime import Session, models, distribute
from ..inpainting.ldm.modules.diffusionmodules.util import timestep_embedding

SIDES = (32, 32, 32, 16, 16, 16, 8, 8, 8, 4, 4, 4, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 32, 32)
FILES = ["embeddings.npz", "vocab.json", "merges.txt", "selected_tags.csv",
         "clip.rknn", "ready-tag.rknn", "sdenc.rknn", "sddec.rknn",
         *(f"mmunet{i:02}.rknn" for i in range(len(SIDES)))]
LOG = logging.getLogger("uvicorn.error")


def tokenize(prompts, root):
    """CLIP byte-pair encoding for internally generated WD tag prompts."""
    vocab = json.loads((root / "vocab.json").read_text(encoding="utf8"))
    merges = (root / "merges.txt").read_text(encoding="utf8").splitlines()[1:48895]
    ranks = {tuple(line.split()): i for i, line in enumerate(merges)}
    keep = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = {v: chr(256 + i) for i, v in enumerate(sorted(set(range(256)) - keep))}
    ids = np.full((len(prompts), 77), vocab["<|endoftext|>"], dtype=np.int64)
    ids[:, 0] = vocab["<|startoftext|>"]
    for row, text in enumerate(prompts):
        tokens = []
        for piece in regex.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+", text.lower()):
            word = [extra.get(v, chr(v)) for v in piece.encode()]
            word[-1] += "</w>"
            while len(word) > 1:
                pair = min(zip(word, word[1:]), key=lambda p: ranks.get(p, float("inf")))
                if pair not in ranks:
                    break
                merged = []
                i = 0
                while i < len(word):
                    if tuple(word[i:i+2]) == pair:
                        merged.append("".join(pair))
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                word = merged
            tokens.extend(vocab[token] for token in word)
        ids[row, 1:1 + min(75, len(tokens))] = tokens[:75]
    return ids


def paired(name, shape, inputs):
    """The two independent inputs per page can occupy at most two workers."""
    outputs = [None] * len(inputs)

    def worker(core, indices):
        with Session(name, shape, core=core) as model:
            for i in indices:
                run = model.run_tensors if shape is None else model.run
                outputs[i] = run(inputs[i])[0]

    distribute(name, list(range(len(inputs))), worker)
    return outputs


@lru_cache(maxsize=2)
def _cpu_model(stem):
    import ncnn
    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = 4
    net.opt.use_fp16_storage = True
    net.opt.use_fp16_arithmetic = True
    if net.load_param(stem + ".param") or net.load_model(stem + ".bin"):
        raise RuntimeError("Cannot load " + stem)
    return net


def vae(name, inputs):
    if settings.mode(name) == "cpu":
        try:
            import ncnn
            start = perf_counter()
            stem = str(models() / name) + ".ncnn"
            net = _cpu_model(stem)
            results = []
            expected = (4, 32, 32) if name == "sd/sdenc" else (3, 256, 256)
            for image in inputs:
                data = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
                with net.create_extractor() as ex:
                    if ex.input(net.input_names()[0], ncnn.Mat(data).clone()):
                        raise RuntimeError("Invalid VAE input")
                    status, tensor = ex.extract(net.output_names()[0])
                    if status:
                        raise RuntimeError("VAE inference failed")
                    output = np.array(tensor, dtype=np.float32, copy=True)
                if output.shape != expected or not np.isfinite(output).all():
                    raise ValueError("Invalid CPU VAE output")
                results.append(output.reshape(-1))
            elapsed = perf_counter() - start
            for _ in results:
                report.record(name, "CPU", elapsed / len(results))
            return results
        except Exception as exc:
            LOG.warning("%s CPU unavailable, falling back to RKNN: %s", name, exc)
    return paired(name, inputs[0].shape, inputs)


def condition(image, root, tables):
    h, w = image.shape[:2]
    scale = 448 / max(h, w)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    x = np.full((448, 448, 3), 255, np.float32)
    i, j = (448 - size[1]) // 2, (448 - size[0]) // 2
    x[i:i+size[1], j:j+size[0]] = cv2.resize(image[:, :, ::-1], size, interpolation=cv2.INTER_AREA)
    with Session("sd/ready-tag", (448, 448, 3)) as model:
        scores = model.run(x)[0]
    with (root / "selected_tags.csv").open(encoding="utf8") as stream:
        tags = [row[1] for row in list(csv.reader(stream))[1:]]
    names = [tags[k] for k in range(4, len(scores)) if scores[k] > 0.75]
    prompts = ["worst quality, low quality, normal quality,text,text,text,text",
               "masterpiece,best quality," + ",".join(names).replace("_", " ")]
    ids = tokenize(prompts, root)
    inputs = tables["token"][ids].astype(np.float32) + tables["position"].astype(np.float32)
    outputs = paired("sd/clip", None, [v[None] for v in inputs])
    return np.stack(outputs).reshape(2, 77, 768)


def predict(x, time, context, cache, stack):
    hidden = []
    for i, side in enumerate(SIDES):
        if 13 <= i <= 24:
            x = np.concatenate((x, hidden.pop()), axis=1)
        with ExitStack() as temporary:
            if i in cache:
                block = cache[i]
            else:
                owner = stack if i in (12, 16, 17) else temporary
                block = owner.enter_context(Session(f"sd/mmunet{i:02}", None))
                if owner is stack:
                    cache[i] = block
            outputs = []
            for j in range(2):
                args = [x[j:j+1]]
                if i not in (0, 3, 6, 9, 25):
                    args.append(time[j:j+1])
                if i in (1, 2, 4, 5, 7, 8, 12) or 16 <= i <= 24:
                    args.append(context[j:j+1])
                outputs.append(block.run_tensors(*args)[0].reshape(-1, side, side))
            x = np.stack(outputs)
            if not np.isfinite(x).all():
                raise ValueError(f"Invalid UNet block {i}")
            if i < 12:
                hidden.append(x)
    return torch.from_numpy(x).chunk(2)


@torch.no_grad()
def repair(image, mask, steps=6):
    if steps not in (6, 50):
        raise ValueError("SD steps must be 6 or 50")
    selection = mask > 0
    result = image.copy()
    if not selection.any():
        return result
    root = models() / "sd"
    with np.load(root / "embeddings.npz", allow_pickle=False) as tables:
        context = condition(image, root, tables)
        weights = {k: torch.from_numpy(tables[k]).float() for k in ("weight0", "bias0", "weight2", "bias2")}
    h, w = selection.shape
    scale = 256 / max(h, w)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    x = np.ones((256, 256, 3), np.float32)
    b = np.zeros((256, 256), bool)
    x[:sh, :sw] = cv2.resize(image.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) / 127.5 - 1
    b[:sh, :sw] = cv2.resize(selection.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0
    encoded = vae("sd/sdenc", [x, x * ~b[..., None]])
    z, masked = [torch.from_numpy(v.reshape(1, 4, 32, 32)) for v in encoded]
    m = torch.from_numpy(b.reshape(32, 8, 32, 8).max((1, 3))).float()[None, None]
    ab = torch.cumprod(1 - torch.linspace(0.00085**0.5, 0.012**0.5, 1000)**2, 0)
    schedule = list(range(981, 0, -20)) if steps == 50 else [951, 761, 571, 381, 191, 1]
    generator = torch.Generator().manual_seed(100)

    def noise():
        return torch.randn(z.shape, generator=generator)

    r = noise()
    if steps == 50:
        z = (1 - m) * z + m * r
        r = ab[981].sqrt() * z + (1 - ab[981]).sqrt() * noise()
    v = r
    cache = {}
    with ExitStack() as stack:
        for index, s in enumerate(schedule):
            alpha = ab[s]
            beta = ab[schedule[index + 1]] if index + 1 < steps else (ab[0] if steps == 50 else torch.tensor(1.))
            v = m * v + (1 - m) * (alpha.sqrt() * z + (1 - alpha).sqrt() * (noise() if steps == 50 else r))
            inputs = torch.cat([v, m, masked], 1).repeat(2, 1, 1, 1)
            t = timestep_embedding(torch.tensor([s, s]), 320)
            t = nn.functional.silu(nn.functional.linear(t, weights["weight0"], weights["bias0"]))
            t = nn.functional.linear(t, weights["weight2"], weights["bias2"])
            neg, pos = predict(inputs.numpy(), t.numpy(), context, cache, stack)
            eps = neg + 7 * (pos - neg)
            v = (v - (1 - alpha).sqrt() * eps) * (beta / alpha).sqrt() + (1 - beta).sqrt() * eps
            LOG.info("RKNN SD step %d/%d", index + 1, steps)
    latent = (v * m + (1 - m) * z)[0].numpy().transpose(1, 2, 0)
    rgb = vae("sd/sddec", [latent])[0].reshape(3, 256, 256).transpose(1, 2, 0)
    if not np.isfinite(rgb).all():
        raise ValueError("Invalid SD output")
    restored = cv2.resize(np.clip((rgb[:sh, :sw] + 1) * 127.5, 0, 255).astype(np.uint8), (w, h))
    result[selection] = restored[selection]
    return result
