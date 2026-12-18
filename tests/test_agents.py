import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.ai.agents import check_edit, safe_edit, supports_label, run_agents, region_confirms


class AgentTests(unittest.TestCase):
    def test_visual_evidence(self):
        self.assertTrue(region_confirms("SAO HA", "SAO HÒA", "SAO HOÀ"))
        self.assertFalse(region_confirms("BAC NINH HOTEL", "BÀCHINH HOTEL", "BAC NINH HOTEL"))
        self.assertFalse(region_confirms("ACONS", "ACOHN", "ACONS"))
        self.assertTrue(region_confirms("SÀN HIN HÜU DÀY 100mm", "SÀN HIỆN HỮU DÀY 100mm",
                                        "SÀN HIỆN HỮU ĐẦY 100mm"))
        self.assertFalse(region_confirms("BỘ LÒ XO CUỐN", "BỘ LÒ XÓ CUỐN", "- BỘ LÒ XO CUỐN"))
        self.assertFalse(region_confirms("WC PN LỚN", "WC PHÒNG NGỦ", "WC PN LỚN"))
        self.assertTrue(region_confirms("580 /m2 Duói 1m2", "580 /m2 Dưới 1m2", "580 đ /m2 Dưới 1m2"))
        self.assertFalse(region_confirms("580 /m2 Duói 1m2", "580 /m2 Dưới 1m2", ""))

    def test_ocr_recovers_joined_words_and_preserves_dimensions(self):
        source = "RAYNHÔM TRÊN 1870"
        edit = dict(before="RAYNHÔM", after="RAY NHÔM", confidence=.9)
        self.assertEqual(check_edit(source, edit, ocr=True)[0], "RAY NHÔM TRÊN 1870")
        edit.update(before="1870", after="1800")
        self.assertEqual(check_edit(source, edit, ocr=True)[0], source)

    def test_protect(self):
        for a, b in [("1870", "1800"), ("D16a150", "D16a160"),
                     ("ETABS", "ETAB"), ("Nguyen", "Nguyễn"),
                     ("THANH KÉO", "THANH NHÔM"), ("=SUM(A1)", "=SUM(B1)")]:
            self.assertEqual(safe_edit(a, dict(before=a, after=b, confidence=.99)), a)
        self.assertEqual(safe_edit("RAY NHM TRN 1870", dict(before="RAY NHM TRN",
                         after="RAY NHÔM TRÊN", confidence=.99)), "RAY NHÔM TRÊN 1870")

    def test_label_evidence(self):
        self.assertFalse(supports_label("DOC_QUOTATION", "LÒ XO", "LÒ XO"))
        self.assertFalse(supports_label("DOC_QUOTATION", "Báo giá", "LÒ XO"))
        self.assertTrue(supports_label("DOC_QUOTATION", "Báo giá", "Báo giá nội thất"))

    @patch("core.ai.agents.OllamaClient")
    def test_resume(self, client):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pause = folder / "pause"
            path = folder / "silver_filled.jsonl"
            row = dict(document_id="a", file_name="a.pdf", chunks=[dict(content="MẶT BẰNG")])
            path.write_text(json.dumps(row) + "\n", encoding="utf8")
            config = dict(model="test", limit=2, roles=["inspect", "summary"])
            model = client.return_value
            model.model = "test"
            model.check.return_value = "digest", False

            def answer(*args, **kwargs):
                if model.request.call_count == 1:
                    pause.touch()
                    result = dict(items=[])
                else:
                    result = dict(keywords=[], quotes=["MẶT BẰNG"])
                return dict(message=dict(content=json.dumps(result)))

            model.request.side_effect = answer
            events = []
            self.assertFalse(run_agents(folder, pause, config, False, notify=events.append))
            self.assertEqual(events[-1]["state"], "paused")
            self.assertEqual(events[-1]["saved"], 0)
            pause.unlink()
            self.assertTrue(run_agents(folder, pause, config, False, notify=events.append))
            self.assertEqual(events[-1]["state"], "complete")
            self.assertEqual(events[-1]["saved"], 1)
            self.assertEqual(events[-1]["hits"], 1)
            self.assertEqual(events[-1]["calls"], 2)
            self.assertEqual([e["role"] for e in events if e["state"] == "request"], ["inspect", "summary"])
            self.assertEqual(model.request.call_count, 2)
            out = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(out["summary"], "MẶT BẰNG")
            self.assertNotIn("labeling", out)
