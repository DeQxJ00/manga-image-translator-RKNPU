"""Per-request telemetry. Record successful calls, never credentials or prompts."""
from contextvars import ContextVar
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

active = ContextVar("rknpu_report", default=None)

STAGES = {"detection", "ocr", "textline_merge", "translating", "mask-generation",
          "inpainting", "rendering", "colorizing", "upscaling", "downscaling"}


class Report:
    def __init__(self, image, config):
        self.start = self.since = perf_counter()
        self.stage = "prepare"
        self.lock = Lock()
        self.timings = {}
        self.calls = {}
        self.size = list(image.size)
        self.settings = config.model_dump(mode="json", include={
            "detector", "ocr", "render", "inpainter", "kernel_size", "mask_dilation_offset",
            "translator", "force_simple_sort", "upscale", "colorizer",
        }, exclude={"translator": {"gpt_config", "translator_chain", "selective_translation"}})
        if config.translator.translator.value == "custom_openai":
            self.settings["translator"]["model"] = os.getenv("CUSTOM_OPENAI_MODEL")

    def progress(self, state):
        if state in ("finished", "skip-no-regions", "skip-no-text", "cancelled", "error-translating"):
            state = "output"
        elif state == "after-translating":
            state = "postprocess"
        elif state not in STAGES:
            return
        now = perf_counter()
        self.timings[self.stage] = self.timings.get(self.stage, 0) + now - self.since
        self.since, self.stage = now, state

    def record(self, name, device, seconds, mask=None):
        key = (self.stage, name, device)
        with self.lock:
            row = self.calls.setdefault(key, dict(stage=self.stage, model=name, device=device,
                                                  calls=0, seconds=0, cores=[]))
            row["calls"] += 1
            row["seconds"] += seconds
            if mask is not None:
                core = {1: 0, 2: 1, 4: 2}.get(mask)
                if mask == 7:
                    row.update(cores=[0, 1, 2], mode="fused")
                else:
                    row["cores"] = sorted(set(row["cores"]) | {core})
                    row["mode"] = "parallel" if len(row["cores"]) > 1 else "single"

    def finish(self, ctx):
        self.progress("finished")
        now = perf_counter()
        self.timings["output"] = self.timings.get("output", 0) + now - self.since
        rows = list(self.calls.values())
        for row in rows:
            row["seconds"] = round(row["seconds"], 6)
        return dict(size=self.size, parameters=self.settings, total_s=round(now-self.start, 6),
                    stages={k: round(v, 6) for k, v in self.timings.items()},
                    models=rows, lines=len(ctx.textlines or []), regions=len(ctx.text_regions or []))


def record(name, device, seconds, mask=None):
    report = active.get()
    if report is not None:
        report.record(name, device, seconds, mask)


def save_report(directory, data):
    path = Path(directory) / "report.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)
