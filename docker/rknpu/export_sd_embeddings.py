"""Extract just the CLIP and timestep tables from the matching SD checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np


def export(source, destination):
    prefix = "cond_stage_model.transformer.text_model.embeddings."
    tensors = {"token": prefix + "token_embedding.weight", "position": prefix + "position_embedding.weight"}
    for layer in (0, 2):
        for kind in ("weight", "bias"):
            tensors[f"{kind}{layer}"] = f"model.diffusion_model.time_embed.{layer}.{kind}"
    with source.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size < 100_000_000:
            raise ValueError("Invalid safetensors header")
        header = json.loads(stream.read(size))
        arrays = {}
        for key, name in tensors.items():
            meta = header[name]
            start, end = meta["data_offsets"]
            if not 0 <= start < end <= source.stat().st_size - size - 8 or end - start > 160_000_000:
                raise ValueError(name)
            stream.seek(8 + size + start)
            dtype = {"F16": "<f2", "F32": "<f4"}[meta["dtype"]]
            arrays[key] = np.frombuffer(stream.read(end - start), dtype).reshape(meta["shape"])
    with destination.open("xb") as output:
        np.savez(output, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.destination)
