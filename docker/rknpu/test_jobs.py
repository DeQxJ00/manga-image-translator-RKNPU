import io
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from contextlib import contextmanager
from threading import Thread
import socket
import uvicorn
import requests


@contextmanager
def local_client(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.02)
            with requests.Session() as session:
                session.trust_env = False

                def call(method):
                    return lambda path, **kw: session.request(method, base + path, timeout=5, **kw)

                yield SimpleNamespace(get=call("GET"), post=call("POST"), patch=call("PATCH"), delete=call("DELETE"))
        finally:
            server.should_exit = True
            thread.join(5)
from PIL import Image

from manga_translator.rknpu import jobs


class PipelineTests(unittest.TestCase):
    def setUp(self):
        from manga_translator.rknpu import chapter
        self.chapter = chapter
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workdir = tmp.name
        self.profile = chapter.Profile(batch_limit=2)
        self.events = []
        self.pages = []
        for i in range(1, 7):
            buf = io.BytesIO()
            Image.new("RGB", (16, 16), (i, 0, 0)).save(buf, "PNG")
            self.pages.append(buf.getvalue())

    async def _translate_until_translation(self, image, cfg):
        import numpy as np
        from manga_translator.utils.generic import Context
        i = image.getpixel((0, 0))[0]
        self.events.append(("prepare", i))
        return Context(img_rgb=np.array(image), text_regions=[SimpleNamespace(text=str(i))])

    async def _apply_post_translation_processing(self, ctx, cfg):
        return ctx.text_regions

    async def _complete_translation_pipeline(self, ctx, cfg):
        i = ctx.input.getpixel((0, 0))[0]
        self.assertEqual(ctx.img_rgb[0, 0, 0], i)
        self.assertEqual(ctx.text_regions[0].translation, "T" + str(i))
        self.events.append(("finish", i))
        ctx.result = ctx.input
        return ctx

    async def translate(self, profile, source):
        import asyncio
        await asyncio.sleep(.04)
        return {k: "T" + v for k, v in source.items()}

    def process(self, pages):
        import asyncio
        import zipfile
        out = io.BytesIO()
        counts = asyncio.run(self.chapter.process(self, pages, self.profile, self.workdir, out))
        with zipfile.ZipFile(out) as archive:
            self.assertEqual(archive.namelist(), [f"{i+1:04d}.png" for i in range(len(pages))])
        return counts

    def test_three_groups_reuse_pixels_and_ids(self):
        with patch.object(self.chapter, "translate_once", self.translate):
            self.assertEqual(self.process(self.pages), (6, 3))
        self.assertLess(self.events.index(("prepare", 3)), self.events.index(("finish", 1)))
        for phase in ("prepare", "finish"):
            self.assertEqual([i for name, i in self.events if name == phase], list(range(1, 7)))

    def test_priority_after_current_page(self):
        original = self._translate_until_translation
        replied = Event()

        async def prepare(image, cfg):
            ctx = await original(image, cfg)
            if ctx.text_regions[0].text == "3":
                self.assertTrue(replied.wait(3))
                time.sleep(.03)
            return ctx

        async def reply(profile, source):
            data = await self.translate(profile, source)
            replied.set()
            return data

        with patch.object(self, "_translate_until_translation", prepare), patch.object(
                self.chapter, "translate_once", reply):
            self.process(self.pages[:4])
        self.assertLess(self.events.index(("finish", 2)), self.events.index(("prepare", 4)))

    def test_parallel_preview_reuses_lanes_and_respects_order(self):
        from contextlib import ExitStack
        from unittest.mock import AsyncMock
        from manga_translator import detection, inpainting, ocr
        import numpy as np

        self.profile.batch_limit = 3
        lanes = self.chapter.resident.Residents(None)
        ready = Event()

        async def detect(cfg, ctx):
            i = ctx.input.getpixel((0, 0))[0]
            self.events.append(("prepare", i))
            if i == 4:
                ready.set()
            return [object()], None, np.zeros((16, 16), dtype=np.uint8)

        async def merge(cfg, ctx):
            return [SimpleNamespace(text=str(ctx.input.getpixel((0, 0))[0]))]

        async def render(cfg, ctx):
            i = ctx.input.getpixel((0, 0))[0]
            self.events.append(("finish", i))
            self.assertEqual(int(ctx.img_rgb[0, 0, 0]), i)
            self.assertEqual(ctx.text_regions[0].translation, "T" + str(i))
            return ctx.img_rgb

        async def translate(profile, source):
            self.assertTrue(ready.wait(5))
            return {k: "T" + v for k, v in source.items()}

        self._run_detection = detect
        self._run_ocr = AsyncMock(return_value=[object()])
        self._run_textline_merge = merge
        self._run_inpainting = AsyncMock(return_value=None)
        self._run_text_rendering = render
        self._revert_upscale = AsyncMock(side_effect=lambda cfg, ctx: ctx)
        with ExitStack() as stack:
            lanes.workers = [stack.enter_context(ThreadPoolExecutor(1)) for _ in range(3)]
            stack.enter_context(patch.object(detection, "get_detector"))
            stack.enter_context(patch.object(inpainting, "get_inpainter"))
            stack.enter_context(patch.object(ocr, "prepare"))
            stack.enter_context(patch.object(self.chapter, "translate_once", translate))
            token = self.chapter.resident.current.set(lanes)
            stack.callback(self.chapter.resident.current.reset, token)
            self.assertEqual(self.process(self.pages), (6, 2))
        self.assertEqual(sorted(i for k, i in self.events if k == "prepare"), list(range(1, 7)))
        self.assertEqual([i for k, i in self.events if k == "finish"], list(range(1, 7)))

    def test_cancel_active_translation_drains_network(self):
        import asyncio
        from concurrent.futures import CancelledError

        job = jobs.Job("batch", self.pages[:2], self.workdir)
        self.addCleanup(job.close)
        job.next_batch = lambda: None
        network_done = Event()

        async def waiting(profile, source):
            job.stop.set()
            try:
                await asyncio.sleep(10)
            finally:
                network_done.set()

        active = self.chapter.active_batch.set(job)
        progress = self.chapter.progress.set(job.update)
        try:
            with patch.object(self.chapter, "translate_once", waiting):
                with self.assertRaises(CancelledError):
                    self.process(self.pages[:2])
            self.assertTrue(network_done.is_set())
            self.assertFalse(any(k == "finish" for k, _ in self.events))
        finally:
            self.chapter.active_batch.reset(active)
            self.chapter.progress.reset(progress)

    def test_translation_error_stops_before_next_group(self):
        with patch.object(self.chapter, "translate_once", side_effect=ValueError("bad response")) as call:
            with self.assertRaisesRegex(ValueError, "bad response"):
                self.process(self.pages)
        self.assertEqual(call.await_count, 1)
        self.assertFalse(any(k == "finish" for k, _ in self.events))

    def test_next_job_preview_and_cancellation(self):
        for cancel in (False, True):
            self.events.clear()
            target = jobs.Job("batch", self.pages[2:4], self.workdir)
            target.version, target.limit = 1, 2
            target.next_batch = lambda: None
            active = self.chapter.active_batch
            settings = jobs.settings.current.set({"version": 1})
            token = active.set(SimpleNamespace(next_batch=lambda: target, take_preview=lambda *args: None))
            try:
                with patch.object(self.chapter, "translate_once", self.translate):
                    self.process(self.pages[:2])
                    self.assertIsNotNone(target.preview)
                    self.assertEqual(target.source.tell(), 0)
                    if cancel:
                        target.stop.set()
                        target.close()
                        self.assertIsNone(target.preview)
                    else:
                        active.set(target)
                        self.process(self.pages[2:4])
                        self.assertEqual([i for k, i in self.events if k == "prepare"], [1, 2, 3, 4])
            finally:
                active.reset(token)
                jobs.settings.current.reset(settings)
                target.close()


class SingleSchedulingTests(unittest.TestCase):
    def test_same_version_overlaps_only_http_and_prioritizes_reply(self):
        from manga_translator.rknpu.single import BoardPool
        waiting, preparing = Event(), Event()
        events = []

        def first(turn):
            turn.stage = lambda stage: waiting.set() if stage == "waiting_render" else None
            events.append("first starts")
            with turn.translating():
                self.assertTrue(preparing.wait(3))
            events.append("first renders")

        def second(turn):
            events.append("second starts")
            preparing.set()
            self.assertTrue(waiting.wait(3))
            turn.checkpoint()
            events.append("second resumes")

        with BoardPool() as pool:
            a = pool.single(1, first)
            b = pool.single(1, second)
            c = pool.single(1, lambda turn: events.append("third starts"))
            for future in (a, b, c):
                future.result(5)
        self.assertEqual(events, ["first starts", "second starts", "first renders",
                                  "second resumes", "third starts"])

    def test_boundaries_and_cancelled_page(self):
        from manga_translator.rknpu.single import BoardPool
        events = []
        blocked, release, crossed = Event(), Event(), Event()

        def first(turn):
            with turn.translating():
                blocked.set()
                self.assertTrue(release.wait(3))
            events.append("first")

        def record(turn, name):
            crossed.set()
            events.append(name)

        for barrier in ("batch", "version"):
            with self.subTest(barrier=barrier), BoardPool() as pool:
                events.clear()
                for flag in (blocked, release, crossed):
                    flag.clear()
                start_gate = Event()
                start = pool.submit(start_gate.wait, 3)
                a = pool.single(1, first)
                self.assertTrue(pool.single(1, record, "cancelled").cancel())
                if barrier == "batch":
                    pool.submit(events.append, "batch")
                b = pool.single(1 if barrier == "batch" else 2, record, "last")
                # Both pages are queued before the board is released.
                start_gate.set()
                start.result(5)
                self.assertTrue(blocked.wait(3))
                self.assertFalse(crossed.wait(.05))
                release.set()
                a.result(5)
                b.result(5)
                self.assertEqual(events, ["first", "batch", "last"] if barrier == "batch"
                                 else ["first", "last"])

    def test_two_in_flight_and_failure_releases_board(self):
        from manga_translator.rknpu.single import BoardPool
        first, second, release, third = Event(), Event(), Event(), Event()

        def page(turn, entered):
            with turn.translating():
                entered.set()
                self.assertTrue(release.wait(3))
                if entered is first:
                    raise ValueError("provider failed")
            return 42

        with BoardPool() as pool:
            a = pool.single(1, page, first)
            self.assertTrue(first.wait(3))
            b = pool.single(1, page, second)
            c = pool.single(1, lambda turn: third.set())
            self.assertTrue(second.wait(3))
            self.assertFalse(third.wait(.05))
            release.set()
            with self.assertRaisesRegex(ValueError, "provider failed"):
                a.result(5)
            self.assertEqual(b.result(5), 42)
            c.result(5)
            self.assertTrue(third.is_set())

    def test_request_provider_cache_is_local(self):
        from manga_translator import translators
        key = object()
        with patch.dict(translators.TRANSLATORS, {key: object}):
            for _ in range(2):
                token = translators.request_cache.set({})
                try:
                    current = translators.get_translator(key)
                    self.assertIs(current, translators.get_translator(key))
                    self.assertNotIn(key, translators.translator_cache)
                    if _:
                        self.assertIsNot(previous, current)
                    previous = current
                finally:
                    translators.request_cache.reset(token)


class JobTests(unittest.TestCase):
    def test_suwayomi_docs(self):
        from manga_translator.rknpu import chapter, suwayomi, suwayomi_docs

        app = FastAPI()
        app.get("/unrelated")(lambda: None)
        helpers = SimpleNamespace(get_ctx=None, to_pil_image=None)
        with patch.dict("sys.modules", {"server.request_extraction": helpers}):
            suwayomi.mount(app, None)
        chapter.mount(app, None, None)
        jobs.mount(app, None, None)
        suwayomi_docs.mount(app)
        with local_client(app) as client:
            ui = client.get("/suwayomi/docs")
            self.assertEqual(ui.status_code, 200)
            self.assertIn("/suwayomi/openapi.json", ui.text)
            schema = client.get("/suwayomi/openapi.json").json()
            paths = schema["paths"]
            self.assertEqual(sum(len(v) for v in paths.values()), 11)
            self.assertIn("application/json", paths["/translate/jobs/{id}/priority"]["patch"]["requestBody"]["content"])
            self.assertIn("priority", schema["components"]["schemas"]["TranslationJob"]["required"])
            self.assertNotIn("/unrelated", paths)
            self.assertNotIn("/translate", paths)
            self.assertIn("/unrelated", client.get("/openapi.json").json()["paths"])
            for name in ("/translate/batch", "/translate/jobs/batch"):
                body = paths[name]["post"]["requestBody"]["content"]["multipart/form-data"]
                fields = schema["components"]["schemas"][body["schema"]["$ref"].split("/")[-1]]["properties"]
                self.assertEqual(fields["images"]["items"]["format"], "binary")
                self.assertEqual(fields["archive"]["format"], "binary")
            result = paths["/translate/jobs/{id}/result"]["get"]["responses"]["200"]
            self.assertIn("application/zip", result["content"])
            self.assertIn("image/png", result["content"])
            self.assertIn("202", paths["/translate/jobs/single"]["post"]["responses"])
            self.assertEqual(set(paths["/translate/jobs/{id}"]), {"get", "delete"})

    def test_priority_contract_and_stable_order(self):
        from manga_translator.rknpu.single import BoardPool
        app = FastAPI()
        barrier = Event()
        order = []
        image = io.BytesIO()
        Image.new("RGB", (8, 8)).save(image, "PNG")
        raw = image.getvalue()
        root = "/translate/jobs"

        def execute(job, *args):
            order.append(job.id)
            job.completed = len(job.sizes)
            job.close()

        with tempfile.TemporaryDirectory() as d, BoardPool() as pool, \
                patch.object(jobs.settings, "read", return_value={}), \
                patch.object(jobs.settings, "configured", return_value=True), \
                patch.object(jobs.Job, "execute", execute):
            pool.submit(barrier.wait, 8)
            jobs.mount(app, SimpleNamespace(pool=pool), d)
            with local_client(app) as client:
                def submit(priority=None, batch=False):
                    r = client.post(root + ("/batch" if batch else "/single"),
                                    files={"images" if batch else "image": raw},
                                    data={} if priority is None else {"priority": priority})
                    self.assertEqual(r.status_code, 202, r.text)
                    return r.json()

                def change(job, value):
                    return client.patch(root + "/" + job["id"] + "/priority", json={"priority": value})

                try:
                    a, b, c, d = submit(), submit(1, True), submit(0), submit(1)
                    self.assertEqual((a["priority"], a["queue_position"], a["preempted"]), (3, 1, False))
                    self.assertEqual(c["queue_position"], 1)
                    self.assertEqual(change(a, 1).json()["queue_position"], 2)
                    self.assertEqual(change(c, 3).json()["queue_position"], 4)
                    for invalid in (-1, 4, 1.5, "0", True, None):
                        self.assertEqual(change(b, invalid).status_code, 422)
                    self.assertEqual(change({"id": "missing"}, 0).status_code, 404)
                    for path, field in [("/single", "image"), ("/batch", "images")]:
                        self.assertEqual(client.post(root + path, files={field: raw},
                                                     data={"priority": 4}).status_code, 422)
                    expected = [j["id"] for j in (a, b, d, c)]
                    self.assertEqual([j["id"] for j in sorted(client.get(root).json(),
                                                              key=lambda x: x["queue_position"])], expected)
                finally:
                    barrier.set()
                pool.submit(lambda: None).result(5)
                self.assertEqual(order, expected)
                self.assertEqual(change(a, 0).status_code, 409)

    def test_lifecycle(self):
        data = io.BytesIO()
        Image.new("RGB", (20, 20)).save(data, "PNG")
        raw = data.getvalue()
        app = FastAPI()
        gate = Event()

        def run(*args):
            gate.wait(5)
            return SimpleNamespace(text_regions=[])

        def batch(*args):
            jobs.chapter.progress.get()("packing", 2)
            output = tempfile.TemporaryFile()
            output.write(b"zip")
            output.seek(0)
            return output, 0, 0, False

        with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(1) as pool, \
                patch.object(jobs.settings, "read", return_value={}), \
                patch.object(jobs.settings, "configured", return_value=True), \
                patch.object(jobs.chapter, "run", batch):
            jobs.mount(app, SimpleNamespace(pool=pool, run=run), d)
            with local_client(app) as client:
                root = "/translate/jobs"

                def submit():
                    response = client.post(root + "/single", files={"image": raw})
                    self.assertEqual(response.status_code, 202, response.text)
                    return root + "/" + response.json()["id"]

                def wait(url, status):
                    for _ in range(100):
                        state = client.get(url).json()
                        if state["status"] == status:
                            return
                        time.sleep(.02)
                    self.fail(state)

                first = submit()
                second = submit()
                self.assertEqual(client.get(second + "/result").status_code, 409)
                self.assertEqual(client.delete(first).status_code, 409)
                self.assertEqual(client.post(second + "/cancel").status_code, 200)
                wait(second, "cancelled")
                gate.set()
                wait(first, "completed")
                for _ in range(2):
                    self.assertEqual(client.get(first + "/result").content, raw)
                self.assertEqual(client.delete(first).status_code, 200)
                self.assertEqual(client.get(first).status_code, 404)
                response = client.post(root + "/batch", files=[("images", raw)] * 2)
                self.assertEqual(response.status_code, 202, response.text)
                url = root + "/" + response.json()["id"]
                wait(url, "completed")
                self.assertEqual(client.get(url + "/result").content, b"zip")
                self.assertEqual(len(client.get(root).json()), 2)
                client.delete(url)
                self.assertEqual(client.post(root + "/single", files={"image": b"bad"}).status_code, 415)


if __name__ == "__main__":
    unittest.main()
