"""RK3588 feature extraction and optional autoregressive decoder acceleration."""
import copy
import logging
from contextlib import ExitStack, contextmanager

import numpy as np
import torch
from torch import nn

from .runtime import Session, models, distribute

WIDTHS = {"ocr32": (256, 512, 768), "ocr48": (256, 512, 1024),
          "ctc": (384, 640, 768, 1152)}
LOG = logging.getLogger(__name__)


class Backbone(nn.Module):
    def __init__(self, original, name):
        super().__init__()
        self.original = original
        self.name = name
        self.shape_model = copy.deepcopy(original).to("meta")

    def forward(self, x):
        batch, channels, h, w = x.shape
        target = next((width for width in WIDTHS[self.name] if width >= w), None)
        if target is None:
            LOG.warning("%s: width %d exceeds compiled profiles, using CPU", self.name, w)
            from time import perf_counter
            from .report import record
            start = perf_counter()
            result = self.original(x)
            record(self.name + " backbone fallback", "CPU", perf_counter() - start)
            return result
        name = self.name if target == 256 else f"{self.name}_{target}x{h}"
        # Trim features to the original CNN length. The three networks have
        # different rounding rules for non-multiple-of-four input widths.
        shape = self.shape_model(torch.empty(1, channels, h, w, device="meta")).shape
        images = nn.functional.pad(x, (0, target - w), value=-1).permute(0, 2, 3, 1)
        inputs = images.detach().numpy()
        outputs = [None] * len(inputs)

        def worker(core, indices):
            with Session(name, (h, target, channels), core=core) as model:
                for index in indices:
                    outputs[index] = model.run(inputs[index])[0]

        distribute(name, list(range(len(inputs))), worker)
        features = np.stack(outputs)
        features = features.reshape(batch, shape[1], 1, -1)
        if features.shape[-1] < shape[-1]:
            raise ValueError(f"{name}: truncated feature map")
        return torch.from_numpy(features[..., :shape[-1]].copy())


class Decoder:
    """Reuse RKNN contexts within one page and release them even on errors."""

    def __init__(self, name):
        self.name = name
        self.sessions = {}
        self.stack = None
        self.cache = {}

    @contextmanager
    def batch(self):
        if self.stack is not None:
            raise RuntimeError("Overlapping OCR inference on the same model")
        with ExitStack() as stack:
            self.stack = stack
            try:
                yield
            finally:
                self.sessions.clear()
                self.cache.clear()
                self.stack = None

    def project(self, suffix, x, rows, groups=1):
        from .settings import cores
        name = self.name + suffix
        chunks = x.detach().reshape(-1, 320).split(rows)
        parts = [None] * len(chunks)
        # Allocate on the owner thread. Workers never share a context or touch the stack.
        for core in cores(name, len(chunks)):
            key = suffix, core
            if key not in self.sessions:
                session = Session(name, (1, rows, 320), core=core)
                self.sessions[key] = self.stack.enter_context(session)

        def worker(core, indices):
            model = self.sessions[suffix, core]
            for index in indices:
                chunk = chunks[index]
                padded = np.zeros((1, rows, 320), dtype=np.float32)
                padded[0, :len(chunk)] = chunk.numpy()
                result = model.run(padded)[0].reshape(groups, rows, -1)
                parts[index] = np.concatenate(list(result), axis=1)[:len(chunk)]

        distribute(name, list(range(len(chunks))), worker)
        return torch.from_numpy(np.concatenate(parts)).reshape(*x.shape[:-1], -1)

    def install(self, net):
        sequence_first = self.name == "ocr32"
        layers = net.decoders.layers if sequence_first else net.decoders

        def split(x):
            return x.reshape(x.shape[0], x.shape[1], 4, 80).transpose(1, 2)

        def prepare(module, inputs, memory):
            # The beam search repeats and reorders these indices exactly as
            # it would the original encoder output, without copying all keys.
            if sequence_first:
                memory = memory.transpose(0, 1)
            b, length, _ = memory.shape
            kv = self.project("kv", memory, 256).reshape(b, length, len(layers), 2, 320)
            for idx, layer in enumerate(layers):
                key = split(kv[:, :, idx, 0])
                if not sequence_first:
                    key = layer.multihead_attn.xpos(
                        key.reshape(-1, length, 80), downscale=True
                    ).reshape(b, 4, length, 80)
                self.cache[idx] = key.contiguous(), split(kv[:, :, idx, 1]).contiguous()
            ids = torch.arange(b).view(b, 1, 1)
            return ids.transpose(0, 1) if sequence_first else ids

        def cross_attention(attn, idx):
            def forward(query, key, value, key_padding_mask=None, q_offset=0, **kwargs):
                indices = key.reshape(-1)
                k, v = (a.index_select(0, indices) for a in self.cache[idx])
                if sequence_first:
                    projected = nn.functional.linear(query.transpose(0, 1),
                                                     attn.in_proj_weight[:320],
                                                     attn.in_proj_bias[:320])
                    q = split(projected) * (80 ** -0.5)
                else:
                    q = split(attn.q_proj(query) * attn.scaling)
                    q = attn.xpos(q.reshape(-1, 1, 80), offset=q_offset).reshape(-1, 4, 1, 80)
                scores = q @ k.transpose(-1, -2)
                if key_padding_mask is not None:
                    scores.masked_fill_(key_padding_mask[:, None, None, :], -torch.inf)
                result = attn.out_proj((scores.softmax(-1) @ v).reshape(-1, 1, 320))
                return (result.transpose(0, 1) if sequence_first else result), None
            return forward

        net.rknn_batch = self.batch
        net.encoders.register_forward_hook(prepare)
        for idx, layer in enumerate(layers):
            layer.linear1.forward = lambda x, i=idx: self.project(f"d{i}", x, 32)
            layer.activation = nn.Identity()
            layer.linear2 = nn.Identity()
            layer.multihead_attn.forward = cross_attention(layer.multihead_attn, idx)
        net.pred1 = nn.Identity()
        groups = 4 if sequence_first else 8
        net.pred.forward = lambda x: self.project(f"d{len(layers)}", x, 32, groups)


def accelerate(net, name):
    net.backbone = Backbone(net.backbone, name)
    if name != "ctc" and (models() / f"{name}kv.rknn").is_file():
        Decoder(name).install(net)
