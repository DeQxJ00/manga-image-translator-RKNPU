"""Unit checks runnable in the worker image without NPU access."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from manga_translator.rknpu import runtime, vision
from manga_translator.detection.default import DefaultDetector, RockchipDefaultDetector


class ResidentTests(unittest.TestCase):
    def test_idle_generation(self):
        from unittest.mock import Mock
        from manga_translator.rknpu import resident
        cache = resident.Residents(Mock())
        close = Mock()
        cache.stack.callback(close)
        cache.models["test"] = 1
        with patch.object(resident, "Timer") as timer:
            with cache.task():
                timer.assert_not_called()
            timer.assert_called_once_with(60, cache.enqueue, (cache.generation,))
            stale = cache.generation
            with cache.task():
                timer.return_value.cancel.assert_called_once()
                cache.expire(stale)
                close.assert_not_called()
            cache.expire(stale)
            close.assert_not_called()
            cache.expire(cache.generation)
            close.assert_called_once()
            self.assertFalse(cache.models)

    def test_resident_reuse(self):
        from unittest.mock import Mock
        from manga_translator.rknpu import resident
        cache = resident.Residents(Mock())
        with patch.object(resident, 'Session') as session:
            cache.warm(True)
            cache.warm(True)
            self.assertEqual(session.call_count, 15)
            with self.assertRaises(ValueError), cache.task():
                raise ValueError()
            self.assertFalse(cache.models)
            self.assertEqual(session.return_value.__exit__.call_count, 15)

    def test_page_core_assignment(self):
        from unittest.mock import Mock
        from manga_translator.rknpu import resident
        cache = resident.Residents(Mock())
        jobs = list(range(8))
        seen = {}
        async def run(i):
            seen[i] = runtime.page_core.get()
        with patch.object(resident, "Session"):
            try:
                cache.warm(False)
                cache.dispatch(jobs, 1, run)
                self.assertEqual(seen, {i: 1 << ((i+1) % 3) for i in jobs})
            finally:
                cache.release()

    def test_resident_handle_borrow(self):
        sentinel = object()
        token = runtime.sessions.set({("aot", (256, 256, 4), 1, 2): sentinel})
        try:
            with runtime.Session("aot", (256, 256, 4), core=2) as model:
                self.assertIs(model, sentinel)
        finally:
            runtime.sessions.reset(token)


class ChapterTests(unittest.TestCase):
    def test_chapter_limits_and_order(self):
        import io
        import zipfile
        from fastapi import HTTPException
        from manga_translator.rknpu import chapter
        self.assertEqual(chapter.Profile().batch_limit, 18)
        for size in (0, 101):
            with self.assertRaises(ValueError):
                chapter.Profile(batch_limit=size)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("10.png", b"B")
            z.writestr("__MACOSX/._1.png", b"ignored")
            z.writestr("2.jpg", b"A")
        self.assertEqual(chapter.unpack(buf.getvalue()), [b"A", b"B"])
        with patch.object(chapter, "MAX_BODY", 1), self.assertRaises(HTTPException) as err:
            chapter.unpack(buf.getvalue())
        self.assertEqual(err.exception.status_code, 413)

    def test_chapter_total_only(self):
        import io
        from fastapi import HTTPException
        from PIL import Image
        from manga_translator.rknpu import web
        buf = io.BytesIO()
        Image.new("RGB", (9, 7)).save(buf, "PNG")
        with patch.object(web, "MAX_BYTES", 10), patch.object(web, "MAX_PIXELS", 10):
            web.validate(buf.getvalue(), chapter=True)
            with self.assertRaises(HTTPException):
                web.validate(buf.getvalue())

    def test_chapter_groups(self):
        import asyncio
        import io
        import tempfile
        import zipfile
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from PIL import Image
        from manga_translator.utils.generic import Context
        from manga_translator.rknpu import chapter

        buf = io.BytesIO()
        Image.new("RGB", (10, 10)).save(buf, "PNG")
        pages = [buf.getvalue()] * 40
        contexts = [Context(text_regions=[SimpleNamespace(text=str(i))]) for i in range(40)]
        engine = SimpleNamespace(_translate_until_translation=AsyncMock(side_effect=contexts))
        out = io.BytesIO()
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                chapter, "translate_once", side_effect=lambda profile, source: source) as call:
            counts = asyncio.run(chapter.process(engine, pages, chapter.Profile(), tmp, out))
            self.assertEqual(counts, (40, 3))
            groups = [c.args[1] for c in call.await_args_list]
            self.assertEqual([len(g) for g in groups], [18, 18, 4])
            self.assertEqual([next(iter(g)) for g in groups], ["1.1", "19.1", "37.1"])
        with zipfile.ZipFile(out) as z:
            self.assertEqual(z.namelist(), [f"{i:04d}.png" for i in range(1, 41)])

    def test_chapter_id_validation(self):
        from manga_translator.rknpu.chapter import parse_reply
        source = {"1.1": "a", "3.1": "b"}
        result = parse_reply('{"3.1":"B","1.1":"A"}', source)
        self.assertEqual([result[k] for k in source], ["A", "B"])
        for bad in ('{}', '{"1.1":"a","1.1":"b","3.1":"c"}', '{"1.1":"A","3.1":""}',
                    '{"1.1":"A","2.1":"B"}', '[]'):
            with self.assertRaises(ValueError):
                parse_reply(bad, source)

    def test_chapter_single_request(self):
        import asyncio
        import io
        import tempfile
        import zipfile
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from PIL import Image
        from manga_translator.utils.generic import Context
        from manga_translator.rknpu import chapter

        pages, contexts = [], []
        for text in ("a", "", "b"):
            buf = io.BytesIO()
            Image.new("RGB", (20, 20)).save(buf, "PNG")
            pages.append(buf.getvalue())
            contexts.append(Context(text_regions=[SimpleNamespace(text=text)] if text else [],
                                    img_rgb=np.zeros((20, 20, 3), dtype=np.uint8)))
        seen = []

        async def finish(ctx, cfg):
            self.assertFalse(cfg.translator.enable_post_translation_check)
            seen.append(ctx.text_regions[0].translation)
            self.assertEqual(ctx.img_rgb.shape, (20, 20, 3))
            ctx.result = ctx.input
            return ctx

        engine = SimpleNamespace(
            _translate_until_translation=AsyncMock(side_effect=contexts),
            _apply_post_translation_processing=AsyncMock(side_effect=lambda ctx, cfg: ctx.text_regions),
            _complete_translation_pipeline=finish)
        out = io.BytesIO()
        profile = chapter.Profile()
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                chapter, "translate_once", return_value={"3.1": "B", "1.1": "A"}) as call:
            asyncio.run(chapter.process(engine, pages, profile, tmp, out))
            call.assert_awaited_once_with(profile, {"1.1": "a", "3.1": "b"})
        self.assertEqual(seen, ["A", "B"])
        with zipfile.ZipFile(out) as z:
            self.assertEqual(z.namelist(), ["0001.png", "0002.png", "0003.png"])


class OCRWidthTests(unittest.TestCase):
    def test_ar_mixed_and_boundary(self):
        from manga_translator.rknpu.ocr import line_batches, WIDTHS, WIDE
        for name, cutoff in (("ocr32", 761), ("ocr48", 1017)):
            widths = [120, cutoff, cutoff + 1, 4089, 4090, 60]
            for profiles in (WIDTHS[name], WIDTHS[name] + WIDE):
                groups = list(line_batches(name, range(6), widths, 16, profiles))
                self.assertEqual(groups, [[0, 1], [2], [3], [4], [5]])

    def test_ocr32_long_positions(self):
        import torch
        from manga_translator.ocr.model_32px import PositionalEncoding
        pos = PositionalEncoding(320, max_len=768)
        expected = PositionalEncoding(320, max_len=1025).pe
        torch.testing.assert_close(pos(torch.zeros_like(expected)), expected)
        torch.testing.assert_close(pos(torch.zeros_like(expected[760:]), 760), expected[760:])
        self.assertEqual(len(pos.pe), 768)

    def test_ctc_mixed_and_boundary(self):
        from manga_translator.rknpu.ocr import line_batches, WIDTHS, WIDE
        widths = [1017, 120, 1018, 2948, 3962, 3963, 3500, 3400, 32]
        for profiles in (WIDTHS["ctc"], WIDTHS["ctc"] + WIDE):
            groups = list(line_batches("ctc", range(len(widths)), widths, 16, profiles))
            self.assertEqual(groups, [[0, 1], [2], [3], [4], [5], [6], [7], [8]])
        normal = list(line_batches("ctc", range(17), [200] * 17, 16, WIDTHS["ctc"]))
        self.assertEqual([len(g) for g in normal], [16, 1])

    def test_ctc_optional_widths_and_missing_tail(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import torch
        from manga_translator.rknpu import ocr
        with TemporaryDirectory() as tmp, patch.object(ocr, "models", return_value=Path(tmp)):
            for width in (384, 1152, 4096):
                Path(tmp, f"ctc_{width}x48.rknn").touch()
            self.assertEqual(ocr.profiles_for("ctc"), (384, 1152, 4096))
            stats = ocr.FallbackStats()
            token = ocr.fallback_stats.set(stats)
            try:
                model = ocr.Backbone(torch.nn.Identity(), "ctc")
                for width in (3083, 4097):
                    x = torch.zeros(1, 3, 48, width)
                    self.assertIs(model(x), x)
                self.assertEqual((stats.calls, stats.lines), (2, 2))
            finally:
                ocr.fallback_stats.reset(token)

    def test_ctc_suffix_preserves_feature_alignment(self):
        import torch
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from manga_translator.rknpu import ocr

        class Shape(torch.nn.Module):
            def forward(self, x):
                return x[:, :1, :1, :x.size(3) // 4 - 1]

        class FakeSession:
            def __init__(self, name, shape, core=None):
                self.width = shape[1]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def run(self, image):
                self.input = image
                return [np.full(self.width // 4 - 1, self.width, np.float32)]

        with TemporaryDirectory() as tmp, patch.object(ocr, "models", return_value=Path(tmp)), \
                patch.object(ocr, "Session", FakeSession):
            for w in (4096, 643):
                Path(tmp, f"ctc_{w}x48.rknn").touch()
            features = ocr.Backbone(Shape(), "ctc")(torch.zeros(1, 3, 48, 3083))
            self.assertEqual(features.shape, (1, 1, 1, 769))
            self.assertTrue(torch.all(features[..., :-80] == 4096))
            self.assertTrue(torch.all(features[..., -80:] == 643))


class BackendTest(unittest.TestCase):
    def test_settings_secrets_and_proxy(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from manga_translator.rknpu import settings
        with TemporaryDirectory() as folder, patch.object(settings, "PATH", Path(folder)/"settings.json"):
            data = settings.update(dict(version=0, proxy="http://localhost:3128", providers={
                "baidu": dict(id="abc", key="private", proxy=True),
                "youdao": dict(id="test", key="private", proxy=False)}))
            self.assertNotIn("key", data["providers"]["baidu"])
            self.assertEqual(settings.PATH.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(ValueError):
                settings.update(dict(version=0, modes={}))
            token = settings.current.set(settings.read())
            try:
                self.assertEqual(settings.connection("baidu")["proxy"], data["proxy"])
                self.assertIsNone(settings.connection("youdao")["proxy"])
            finally:
                settings.current.reset(token)

    def test_upscale_edges_and_alpha(self):
        from PIL import Image
        from manga_translator.rknpu import upscale
        image = Image.new("RGBA", (97, 33), (240, 12, 18, 123))
        with patch.object(upscale, "available", return_value=["waifu2x"]), patch.object(upscale, "Session") as session:
            run = session.return_value.__enter__.return_value.run
            run.return_value = [np.full((3, 192, 192), .5, np.float32)]
            out = upscale.upscale(image, "waifu2x", 2)
            self.assertEqual(out.size, (194, 66))
            self.assertEqual(out.getpixel((193, 65)), (128, 128, 128, 123))
            self.assertEqual(run.call_count, 2)
            with self.assertRaises(ValueError):
                upscale.check(image, "waifu2x", 4)

    def test_compact_superresolution_guard(self):
        from manga_translator.rknpu.upscale import pixel_limit
        self.assertEqual(pixel_limit(None), 16_000_000)
        self.assertEqual(pixel_limit(dict(stage="rendering", compact=True)), 16_000_000)
        self.assertEqual(pixel_limit(dict(stage="upscaling", compact=False)), 16_000_000)
        self.assertEqual(pixel_limit(dict(stage="upscaling", compact=True)), 32_000_000)

    def test_parallel_decoder_order(self):
        from manga_translator.rknpu import ocr, settings
        import torch
        token = settings.current.set({"modes": {"decoder": "parallel"}})
        try:
            with patch.object(ocr, "Session") as constructor:
                model = constructor.return_value.__enter__.return_value
                model.run.side_effect = lambda padded: [padded]
                decoder = ocr.Decoder("ocr32")
                x = torch.arange(101*320, dtype=torch.float32).reshape(101,320)
                with decoder.batch():
                    self.assertTrue(torch.equal(decoder.project("d1", x, 32), x))
                self.assertEqual([c.kwargs["core"] for c in constructor.call_args_list], [1,2,4])
        finally:
            settings.current.reset(token)

    def test_clip_two_prompts(self):
        from manga_translator.rknpu import diffusion, settings
        token = settings.current.set({"modes": {"sd/clip": "parallel"}})
        try:
            with patch.object(diffusion, "Session") as constructor:
                model = constructor.return_value.__enter__.return_value
                model.run_tensors.side_effect = lambda v: [v]
                self.assertEqual(diffusion.paired("sd/clip", None, [9, 7]), [9, 7])
                self.assertEqual(sorted(c.kwargs["core"] for c in constructor.call_args_list), [1, 2])
        finally:
            settings.current.reset(token)

    def test_vae_modes_and_fallback(self):
        from manga_translator.rknpu import settings, diffusion
        keys = ("sd/sdenc", "sd/sddec")
        settings.validate_modes({k: "cpu" for k in keys})
        with self.assertRaises(ValueError):
            settings.validate_modes({"sd/unet": "cpu"})
        token = settings.current.set({"modes": {k: "cpu" for k in keys}})
        try:
            with patch.object(diffusion, "_cpu_model", side_effect=FileNotFoundError), \
                    patch.object(diffusion, "paired", return_value=["fallback"]) as paired:
                inputs = [np.zeros((32, 32, 4), np.float32)]
                self.assertEqual(diffusion.vae(keys[1], inputs), ["fallback"])
                paired.assert_called_once_with(keys[1], inputs[0].shape, inputs)
        finally:
            settings.current.reset(token)

    def test_settings_modes(self):
        from manga_translator.rknpu import settings
        with self.assertRaises(ValueError):
            settings.validate_modes({"paddle": "fused"})
        token = settings.current.set({"modes": {k: spec[3] for k, spec in settings.SPECS.items()}})
        try:
            self.assertEqual(settings.mode("ocr48d5"), "fused")
            self.assertEqual(settings.mode("ocr48_512x48"), "parallel")
            self.assertEqual(settings.mode("sd/mmunet05"), "fused")
            self.assertEqual(settings.cores("paddle", 6), [1, 2, 4])
            self.assertEqual(settings.cores("paddle", 1), [1])
        finally:
            settings.current.reset(token)

    def test_both_detectors_implement_their_interface(self):
        self.assertFalse(DefaultDetector.__abstractmethods__)
        self.assertFalse(RockchipDefaultDetector.__abstractmethods__)

    def test_masked_edge_tiles_and_rgb_order(self):
        image = np.zeros((197, 211, 3), dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[0, 0] = mask[-1, -1] = 255
        with patch.object(vision, "Session") as session:
            call = session.return_value.__enter__.return_value.run
            output = np.zeros((3, 256, 256), dtype=np.float32)
            output[0] = 1
            output[2] = -1
            call.return_value = [output]
            result = vision.inpaint(image, mask)
            self.assertEqual(call.call_count, 2)
            self.assertTrue(np.all(result[mask > 0] == [255, 128, 0]))
            self.assertTrue(np.array_equal(result[mask == 0], image[mask == 0]))
            self.assertFalse(image.any())

    def test_report_isolation_and_core_modes(self):
        from manga_translator.rknpu.report import Report
        from manga_translator.config import Config
        from PIL import Image
        import json
        config = Config()
        config.translator.gpt_config = "SECRET_PATH"
        report = Report(Image.new("RGB", (10, 10)), config)
        config.detector.detection_size = 999
        report.progress("inpainting")
        for core in (1, 2, 4):
            report.record("packed256", "NPU", .1, core)
        report.record("test", "NPU", .2, 7)
        report.record("paddle", "NPU", .3, 4)
        from types import SimpleNamespace
        data = report.finish(SimpleNamespace(textlines=[], text_regions=[]))
        self.assertNotIn("SECRET_PATH", json.dumps(data))
        self.assertNotEqual(data["parameters"]["detector"]["detection_size"], 999)
        self.assertEqual([m["mode"] for m in data["models"]], ["parallel", "fused", "single"])
        self.assertEqual(data["models"][0]["cores"], [0, 1, 2])
        self.assertEqual(data["models"][2]["cores"], [2])
        self.assertAlmostEqual(sum(data["stages"].values()), data["total_s"], places=5)

    def test_text_detector_tiles_and_paddle_core(self):
        from manga_translator.detection import rockchip_text
        image = np.zeros((701, 499, 3), dtype=np.uint8)
        for name, side, shape in (("paddle", 512, (1, 701, 499)), ("craft", 192, (2, 351, 250))):
            with patch.object(rockchip_text, "Session") as session:
                run = session.return_value.__enter__.return_value.run
                run.return_value = [np.ones((shape[0], side, side), np.float32)]
                scores = rockchip_text.score_maps(image, 701, name)
                self.assertEqual(scores.shape, shape)
                self.assertTrue((scores == 1).all())
                if name == "paddle":
                    self.assertEqual(session.call_args.kwargs["core"], 4)

    def test_detection_tile_alignment(self):
        from unittest.mock import Mock
        model = Mock()
        model.run.side_effect = lambda tile: (None, tile[:, :, 0], tile[:, :, :2].transpose(2, 0, 1))
        for h, w in [(121, 103), (405, 562), (256, 256)]:
            image = np.random.default_rng(44).integers(0, 255, (h, w, 3), dtype=np.uint8)
            db, mask = vision._tiled_maps(image, model, (256, 256), ctd=True)
            np.testing.assert_allclose(db.transpose(1, 2, 0), image[:, :, :2] / 255)
            np.testing.assert_allclose(mask[0], image[:, :, 0] / 255)

    def test_aot_resize_preserves_unmasked_pixels(self):
        import asyncio
        from manga_translator.inpainting import RockchipAOT
        image = np.zeros((40, 60, 3), dtype=np.uint8)
        mask = np.zeros((40, 60), dtype=np.uint8)
        mask[15, 11] = 255
        with patch.object(vision, "inpaint", side_effect=lambda x, m: np.full_like(x, 255)) as paint:
            out = asyncio.run(RockchipAOT()._inpaint(image, mask, None, 30))
            self.assertEqual(paint.call_args.args[0].shape, (20, 30, 3))
            self.assertTrue(paint.call_args.args[1].any())
            self.assertTrue((out[mask > 0] == 255).all())
            self.assertFalse(out[mask == 0].any())

    def test_lama_edges_and_core_partition(self):
        from manga_translator.rknpu import lama
        image = np.full((197, 211, 3), 18, dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[:2, :2] = mask[-2:, -2:] = mask[190:195, 190:195] = 255
        for variant, channels in [("mpe", 9), ("large", 4)]:
            with patch.dict(os.environ, RKNPU_LAMA_CORES="3"), patch.object(lama, "Session") as session:
                run = session.return_value.__enter__.return_value.run
                run.return_value = [np.zeros((3, 256, 256), dtype=np.float32)]
                output = lama.repair(image, mask, variant)
                self.assertEqual(sorted(call.kwargs["core"] for call in session.call_args_list), [1, 2, 4])
                self.assertEqual(run.call_count, 4)
                self.assertEqual(run.call_args.args[0].shape, (256, 256, channels))
                np.testing.assert_array_equal(output[mask == 0], image[mask == 0])
                self.assertTrue((output[mask > 0] == (0 if variant == "mpe" else 128)).all())

    def test_sd_steps_and_empty_mask(self):
        from manga_translator.config import InpainterConfig
        from manga_translator.rknpu import diffusion
        self.assertEqual(InpainterConfig().sd_steps, 6)
        with self.assertRaises(ValueError):
            InpainterConfig(sd_steps=999)
        image = np.ones((20, 30, 3), dtype=np.uint8)
        np.testing.assert_array_equal(diffusion.repair(image, np.zeros((20, 30)), 50), image)

    def test_sd_replaces_only_masked_pixels(self):
        from manga_translator.rknpu import diffusion
        import torch
        image = np.full((31, 19, 3), 40, dtype=np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[5:8, 3:9] = 255
        for steps in (6, 50):
            with patch.object(diffusion, "Session") as session, patch.object(diffusion, "condition"), \
                 patch.object(diffusion.np, "load") as tables, patch.object(diffusion, "predict") as predict:
                tables.return_value.__enter__.return_value.__getitem__.side_effect = {
                    "weight0": np.zeros((1, 320), "f"), "weight2": np.zeros((1, 1), "f"),
                    "bias0": np.zeros(1, "f"), "bias2": np.zeros(1, "f"),
                }.__getitem__
                predict.return_value = (torch.zeros(1, 4, 32, 32),) * 2
                session.return_value.__enter__.return_value.run.side_effect = [
                    [np.zeros(4096, "f")], [np.zeros(4096, "f")], [np.zeros(3*256*256, "f")]]
                out = diffusion.repair(image, mask, steps)
                self.assertEqual(predict.call_count, steps)
                np.testing.assert_array_equal(out[mask == 0], image[mask == 0])
                self.assertTrue((out[mask > 0] == 127).all())

    def test_empty_mask_does_not_open_session(self):
        image = np.zeros((3, 2, 3), dtype=np.uint8)
        with patch.object(vision, "Session") as session:
            result = vision.inpaint(image, np.zeros((3, 2), dtype=np.uint8))
            session.assert_not_called()
            self.assertIsNot(result, image)
            with self.assertRaises(ValueError):
                vision.inpaint(image, np.zeros((2, 3), dtype=np.uint8))

    @patch.dict(os.environ, MANGA_RKNPU_CORE="3")
    def test_reject_unknown_mask(self):
        with self.assertRaises(ValueError):
            with runtime.Session("missing", (1, 1, 3)):
                self.fail()

    @patch.object(runtime.Path, "is_file", return_value=True)
    @patch.object(runtime, "library")
    def test_release_on_error(self, load, exists):
        lib = load.return_value
        lib.rknn_init.return_value = lib.rknn_set_core_mask.return_value = 0
        lib.rknn_inputs_set.return_value = lib.rknn_run.return_value = 0
        lib.rknn_outputs_get.return_value = lib.rknn_outputs_release.return_value = 0
        lib.rknn_destroy.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            with runtime.Session("sample", (1, 1, 3)) as session:
                with patch.object(np.ctypeslib, "as_array", side_effect=RuntimeError("copy failed")):
                    session.run(np.zeros((1, 1, 3)))
        lib.rknn_outputs_release.assert_called_once()
        lib.rknn_destroy.assert_called_once()


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def test_migrate_provider_settings(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from manga_translator.rknpu import settings
        with TemporaryDirectory() as folder, patch.object(settings, "PATH", Path(folder)/"settings.json"):
            old = settings.read()
            old["providers"] = dict(custom_openai=dict(key="old-secret", base="http://old/v1", model="model", proxy=False))
            settings.PATH.write_text(json.dumps(old))
            self.assertEqual(set(settings.read()["providers"]), set(settings.ENV))
            payload = dict(version=0, proxy="", providers={"custom_openai": dict(base="http://different/v1", proxy=False)})
            with self.assertRaises(ValueError):
                settings.update(payload)
            payload["providers"]["custom_openai"].update(base="http://old/v1", key="")
            self.assertNotIn("old-secret", json.dumps(settings.update(payload)))
            self.assertEqual(settings.read()["providers"]["custom_openai"]["key"], "old-secret")

    async def test_provider_clients(self):
        from unittest.mock import AsyncMock, MagicMock
        from types import SimpleNamespace
        from manga_translator.rknpu import settings
        from manga_translator.config import Translator, TranslatorConfig
        from manga_translator.translators import TRANSLATORS
        data = settings.read()
        data["proxy"] = "http://localhost:8888"
        token = settings.current.set(data)
        try:
            for name, values in data["providers"].items():
                with self.subTest(name=name):
                    for k in settings.ENV[name]:
                        values[k] = "https://example.invalid/v1" if k == "base" else name + "-" + k
                    values["proxy"] = True
                    self.assertNotIn("key", settings.public(data)["providers"][name])
                    config = TranslatorConfig(translator=name, target_lang="CHS")
                    self.assertEqual(config.translator_gen.translators[0], Translator(name))
                    client = TRANSLATORS[Translator(name)]()
                    client.parse_args(config)
                    if name in settings.CHAT:
                        try:
                            self.assertEqual(client.client.api_key, values["key"])
                            response = SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
                            with patch.object(client.client.chat.completions, "create", new=AsyncMock(return_value=response)) as send:
                                self.assertEqual(await client._request_translation("Chinese", "test"), "ok")
                                self.assertEqual(send.call_args.kwargs["model"], values["model"])
                        finally:
                            await client.client.close()
                    else:
                        payload = {"deepl": {"translations": [{"text": "ok"}]},
                                   "caiyun": {"target": ["ok"]},
                                   "youdao": {"translation": ["ok"]},
                                   "baidu": {"trans_result": [{"dst": "ok"}]}}[name]
                        with patch("aiohttp.ClientSession") as create:
                            session = MagicMock()
                            create.return_value.__aenter__.return_value = session
                            send = session.get if name == "baidu" else session.post
                            resp = MagicMock()
                            send.return_value.__aenter__.return_value = resp
                            resp.json = AsyncMock(return_value=payload)
                            self.assertEqual(await client._translate("auto", "zh", ["hello"]), ["ok"])
                            self.assertEqual(send.call_args.kwargs["proxy"], data["proxy"])
        finally:
            settings.current.reset(token)


class WebTests(unittest.TestCase):
    def test_suwayomi_profile(self):
        from manga_translator.rknpu.suwayomi import Profile, validate_profile
        conf = Profile(pre_scale="video", upscaler="manga").translation()
        self.assertEqual(conf.translator.target_lang, "CHS")
        self.assertEqual(conf.upscale.upscale_ratio, 4)
        self.assertTrue(conf.upscale.revert_upscaling)
        self.assertEqual(conf.inpainter.inpainter.value, "lama_large")
        for invalid in ({"upscaler": "off"}, {"translator": "none"}, {"key": "not-stored"},
                        {"font": "../font"}, {"sd_steps": 20}):
            with self.assertRaises(ValueError):
                validate_profile(invalid)

    def test_colorizer_default_override_and_missing_model(self):
        from fastapi import HTTPException
        from manga_translator.rknpu import settings, resident
        from manga_translator.rknpu.suwayomi import Profile, translation_profile, validate_profile

        self.assertEqual(Profile().translation().colorizer.colorizer.value, "none")
        data = {"suwayomi": {"colorizer": "mc2", "ocr": "48px_ctc", "inpainter": "default"}}
        with patch.object(settings, "available_models", return_value=[]):
            self.assertEqual(translation_profile(data, "none").colorizer, "none")
            with self.assertRaises(ValueError):
                validate_profile(data["suwayomi"])
            with self.assertRaises(HTTPException) as error:
                translation_profile({}, "mc2")
            self.assertEqual(error.exception.status_code, 422)
        with patch.object(settings, "available_models", return_value=["mc2"]):
            profile = translation_profile(data)
            self.assertEqual(profile.translation().colorizer.colorizer.value, "mc2")
            self.assertFalse(resident.eligible(profile, [(512, 768)] * 3))
            self.assertEqual(validate_profile({"colorizer": "mc2"})["colorizer"], "mc2")
            with self.assertRaises(ValueError):
                validate_profile({"colorizer": "unknown"})

    def test_mc2_respects_shape_alpha_and_overlapping_strips(self):
        import asyncio
        from PIL import Image
        from manga_translator.colorization import rknpu as colorization
        model = colorization.MangaColorizationV2()
        with patch.object(colorization, "Session") as session:
            run = session.return_value.__enter__.return_value.run
            values = np.broadcast_to(np.array([.6, 0, -.5])[:, None, None], (3, 320, 320))
            run.return_value = [values.flatten()]
            for size, calls in [((8192, 1280), 4), ((96, 768), 5), ((123, 57), 2), ((37, 61), 1)]:
                run.reset_mock()
                page = Image.new("RGBA", size, (125, 125, 125, 192))
                result = asyncio.run(model.colorize(page, 320))
                self.assertEqual(run.call_count, calls)
                self.assertEqual(run.call_args.args[0].shape, (320, 320, 1))
                self.assertEqual(result.size, size)
                self.assertEqual(result.getchannel("A").getextrema(), (192, 192))
                red, green, blue, _ = result.getpixel((0, 0))
                self.assertGreater(red, green)
                self.assertGreater(green, blue)
                self.assertTrue(all(a == b for a, b in result.getextrema()))

    def test_translation_size_rules(self):
        from manga_translator.rknpu.suwayomi import Profile
        p = Profile(pre_scale="waifu2x", pre_max_width=650, pre_min_height=924, max_width=400)
        self.assertEqual(p.translation((650, 924)).upscale.upscale_ratio, 2)
        self.assertFalse(p.matches_size(650, 924))
        self.assertIsNone(p.translation((651, 924)).upscale.upscale_ratio)
        p.pre_size_match = "any"
        self.assertEqual(p.translation((651, 924)).upscale.upscale_ratio, 2)
        self.assertIsNone(p.translation((651, 923)).upscale.upscale_ratio)
        with self.assertRaises(ValueError):
            Profile(pre_max_height=1, pre_min_height=2)

    def test_upscale_ranges(self):
        from manga_translator.rknpu.suwayomi import Profile
        for pre in (False, True):
            self.assertTrue(Profile().matches_size(1200, 1500, pre=pre))
            self.assertFalse(Profile().matches_size(1201, 1500, pre=pre))
            self.assertTrue(Profile(max_width=None, pre_max_width=None).matches_size(1201, 1500, pre=pre))
        for mode in ("all", "any"):
            self.assertTrue(Profile(size_match=mode).matches_size(9, 7))
            self.assertFalse(Profile(size_match=mode, max_width=None, min_height=8).matches_size(9, 7))
            rule = Profile(size_match=mode, min_width=9, max_width=9, max_height=7)
            self.assertTrue(rule.matches_size(9, 7))
            self.assertEqual(rule.matches_size(9, 8), mode == "any")
            self.assertFalse(rule.matches_size(8, 8))
        with self.assertRaises(ValueError):
            Profile(min_width=9, max_width=8)

    def test_suwayomi_image_api(self):
        import io
        from types import SimpleNamespace
        from concurrent.futures import ThreadPoolExecutor
        from fastapi import FastAPI
        import asyncio
        from fastapi import UploadFile
        from PIL import Image
        from unittest.mock import AsyncMock
        from manga_translator.rknpu import suwayomi, settings

        app = FastAPI()
        buf = io.BytesIO()
        Image.new("RGB", (9, 7)).save(buf, "JPEG")
        raw = buf.getvalue()
        def post(path):
            endpoint = next(r.endpoint for r in app.routes if r.path == path)
            req = SimpleNamespace(url=SimpleNamespace(path=path))
            return asyncio.run(endpoint(req, UploadFile(io.BytesIO(raw), filename="page.jpg")))

        with ThreadPoolExecutor(1) as pool, patch.object(settings, "read", return_value={"suwayomi": {}}), \
                patch.object(settings, "configured", return_value=True), \
                patch.object(suwayomi.upscale, "upscale") as enlarge:
            translate = AsyncMock()
            helpers = SimpleNamespace(get_ctx=translate, to_pil_image=AsyncMock(return_value=Image.open(io.BytesIO(raw))))
            with patch.dict("sys.modules", {"server.request_extraction": helpers}):
                suwayomi.mount(app, SimpleNamespace(pool=pool))
            enlarge.return_value = Image.new("RGB", (18, 14))
            res = post("/upscale")
            self.assertEqual(res.headers["X-Suwayomi-Result"], "upscaled")
            self.assertEqual(Image.open(io.BytesIO(res.body)).size, (18, 14))
            translate.assert_not_called()
            with patch.object(settings, "read", return_value={"suwayomi": {"max_width": 8}}):
                skipped = post("/upscale")
                self.assertEqual(skipped.headers["X-Suwayomi-Result"], "skipped-size")
                self.assertEqual(skipped.body, raw)
            translate.return_value = SimpleNamespace(text_regions=[], result=None)
            self.assertEqual(post("/translate/single").body, raw)
            translate.return_value.img_colorized = Image.new("RGB", (9, 7), "red")
            with patch.object(settings, "read", return_value={"suwayomi": {"colorizer": "mc2"}}), \
                    patch.object(settings, "available_models", return_value=["mc2"]):
                res = post("/translate/single")
                self.assertEqual(res.headers["X-Suwayomi-Result"], "colorized")
                self.assertEqual(Image.open(io.BytesIO(res.body)).getpixel((0, 0)), (255, 0, 0))
            translate.return_value = SimpleNamespace(
                text_regions=[SimpleNamespace(text="a", translation="b")], result=Image.new("RGB", (9, 7)))
            res = post("/translate/single")
            self.assertEqual(res.headers["X-Suwayomi-Result"], "translated")
            self.assertEqual(res.headers["content-type"], "image/png")
            enlarge.assert_called_once()
            enlarge.side_effect = ValueError("missing model")
            res = post("/upscale")
            self.assertEqual(res.headers["X-Suwayomi-Result"], "fallback")
            self.assertEqual(res.body, raw)
            self.assertEqual(res.headers["content-type"], "image/jpeg")

    def test_upload(self):
        from manga_translator.rknpu.web import validate
        from fastapi import HTTPException
        import cv2
        validate(cv2.imencode(".png", np.zeros((4, 4, 3), np.uint8))[1].tobytes())
        for data, status in [(b"invalid", 415), (b"x" * (16 * 1024**2 + 1), 413)]:
            with self.assertRaises(HTTPException) as error:
                validate(data)
            self.assertEqual(error.exception.status_code, status)


if __name__ == "__main__":
    unittest.main()
