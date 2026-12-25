import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from core.ai.ai_client import OllamaClient
from core.ai.llm_policy import apply_batch_policy, llm_enabled


@patch.dict(os.environ, SILVER_LLM_ENABLED="0")
class PolicyTests(unittest.TestCase):
    def test_block_before_network(self):
        from silver_transfer.image_context import choose_lead
        from silver_transfer.image_observations import request
        from silver_transfer.pdf_semantic.vlm import OllamaClient as PdfClient, VlmError
        client = OllamaClient("test")
        with patch.object(client.opener, "open") as api, patch("requests.sessions.Session.send") as send:
            with self.assertRaises(ValueError):
                client.check()
            with self.assertRaises(ValueError):
                request(None, "test", "", {})
            with self.assertRaises(ValueError):
                choose_lead("test", {}, [])
            self.assertFalse(PdfClient.available(None))
            with self.assertRaises(VlmError):
                PdfClient.generate(None, "test", "", {})
            api.assert_not_called()
            send.assert_not_called()
            os.environ["SILVER_LLM_ENABLED"] = "1"
            self.assertTrue(llm_enabled())
            api.return_value.__enter__.return_value.read.return_value = b"{}"
            client.request("/api/chat", {})
            api.assert_called_once()

    def test_flags(self):
        opts = SimpleNamespace(vlm=True, pdf_semantic=True, agents={"roles": ["spell"]})
        apply_batch_policy(opts)
        self.assertFalse(any(vars(opts).values()))
        self.assertEqual(os.environ["SILVER_AERO_ENABLED"], "0")

    def test_image_fill(self):
        from silver_transfer.fill_silver import main
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            image = root / "a.jpg"
            image.touch()
            template = Path(tmp) / "in.jsonl"
            output = Path(tmp) / "out.jsonl"
            template.write_text(json.dumps(dict(file_name=image.name, file_path=str(image),
                                                 document_id="d", version_id="v", chunks=[])))
            with patch("requests.sessions.Session.send") as send:
                main(["--image-captions", "--template", str(template), "--raw-root", str(root),
                      "--output", str(output)])
                send.assert_not_called()
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(row["status"], "METADATA_ONLY")
            self.assertEqual(row["chunks"], [])
