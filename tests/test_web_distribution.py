import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from runtime import head_stage_v6_server, head_study_server, serve


class WebDistributionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.web = self.root / "web"
        shutil.copytree(serve.web, self.web, ignore=shutil.ignore_patterns("*.bundle.js"))

    def test_source_checkout_and_stale_or_rebuilt_bundle(self):
        app = FastAPI()
        app.mount("/", serve.BrowserFiles(directory=self.web))
        with TestClient(app) as client:
            for name in ("studio", "eye-lab", "head-study", "head-stage-v6"):
                response = client.get(f"/{name}.bundle.js?v=previous")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, (self.web / (name + ".js")).read_bytes())

            bundle = self.web / "studio.bundle.js"
            bundle.write_bytes(b"old checkout")
            self.assertEqual(client.get("/studio.bundle.js").content, (self.web / "studio.js").read_bytes())
            bundle.write_bytes(b"rebuilt standalone")
            entry = {"sha256": hashlib.sha256(bundle.read_bytes()).hexdigest()}
            (self.web / "vendor/studio.json").write_text(json.dumps(entry), encoding="utf-8")
            self.assertEqual(client.get("/studio.bundle.js").content, bundle.read_bytes())
            (self.web / "vendor/studio.json").unlink()
            (self.web / "studio.js").unlink()
            self.assertEqual(client.get("/studio.bundle.js").content, bundle.read_bytes())

    def test_private_previews_serve_their_own_offline_modules(self):
        handler = head_study_server.Handler.__new__(head_study_server.Handler)
        with patch.object(head_study_server, "ROOT", self.root):
            paths = self.module_paths("head-study")
            for name in paths:
                self.assertEqual(Path(handler.translate_path("/web/" + name)), self.web / name)
            self.assertEqual(Path(handler.translate_path("/web/head-study.bundle.js")), self.web / "head-study.js")
            self.assertFalse(Path(handler.translate_path("/web/studio.js")).exists())

        with patch.object(head_stage_v6_server, "ROOT", self.root), TestClient(head_stage_v6_server.app) as client:
            for name in self.module_paths("head-stage-v6"):
                self.assertEqual(client.head("/web/" + name).status_code, 200, name)
            self.assertEqual(client.get("/web/head-stage-v6.bundle.js").content, (self.web / "head-stage-v6.js").read_bytes())
            self.assertEqual(client.get("/web/studio.js").status_code, 404)

    def module_paths(self, name):
        paths = json.loads((self.web / "vendor" / (name + ".json")).read_text(encoding="utf-8"))["modules"]
        for module in paths:
            self.assertTrue((self.web / module).is_file(), module)
        return paths
