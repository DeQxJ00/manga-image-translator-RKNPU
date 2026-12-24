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

                yield SimpleNamespace(get=call("GET"), post=call("POST"), delete=call("DELETE"))
        finally:
            server.should_exit = True
            thread.join(5)
from PIL import Image

from manga_translator.rknpu import jobs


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
            self.assertEqual(sum(len(v) for v in paths.values()), 10)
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
