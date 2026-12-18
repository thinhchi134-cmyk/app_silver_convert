import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.ai.file_describe import FileDescriber, describe_files


def _record(name, *contents, status="SUCCESS", file_path=None):
    return {"file_path": file_path or f"a/{name}", "file_name": name, "status": status,
            "chunks": [{"chunk_no": index + 1, "section_title": "", "content": content,
                        "provenance": {"stage": "pdf_text"}}
                       for index, content in enumerate(contents)]}


def _write_jsonl(path, records):
    with path.open("w", encoding="utf8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


class FakeClient:
    """Client giả: describe_answer cho lời gọi schema mô tả, check_answer cho lời gọi check."""

    def __init__(self, describe_answer, check_answer):
        self.model = "fake-model"
        self.describe_answer = describe_answer
        self.check_answer = check_answer
        self.payloads = []

    def request(self, path, payload, timeout=None):
        from core.ai.file_describe import _DESC_SCHEMA
        self.payloads.append(payload)
        answer = self.describe_answer if payload.get("format") == _DESC_SCHEMA else self.check_answer
        if answer is None:
            raise OSError("fake llm down")
        return {"message": {"content": json.dumps(answer, ensure_ascii=False)}}


DESC = {"description": "Bản vẽ kết cấu tờ S06 của dự án Estella.",
        "keywords": ["S06", "Estella"], "quotes": ["HỢP ĐỒNG S06"]}
CHECK_MATCH = {"verdict": "match", "reason": "khớp bằng chứng"}


class FileDescribeTests(unittest.TestCase):
    def run_describe(self, folder, records, client, **kwargs):
        silver = Path(folder) / "silver.jsonl"
        _write_jsonl(silver, records)
        output = Path(folder) / "copy.jsonl"
        with patch.object(FileDescriber, "_ensure_client", return_value=client):
            summary = describe_files(silver, out=output, **kwargs)
        return summary, _read_jsonl(output)[0]

    def test_accepted_writes_detail(self):
        with TemporaryDirectory() as folder:
            client = FakeClient(DESC, CHECK_MATCH)
            summary, record = self.run_describe(
                folder, [_record("s06.pdf", "HỢP ĐỒNG S06 bản vẽ kết cấu Estella")], client)
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(summary["llm_calls"], 2)
            self.assertEqual(record["detail"], DESC["description"])
            self.assertEqual(record["detail_info"]["verdict"], "match")
            self.assertEqual(record["detail_info"]["source"], "jsonl")

    def test_grounding_rejects_quote_not_in_source(self):
        with TemporaryDirectory() as folder:
            bad = {**DESC, "quotes": ["Cây cầu dây vòm Đà Nẵng"]}
            summary, record = self.run_describe(
                folder, [_record("s06.pdf", "HỢP ĐỒNG S06 bản vẽ kết cấu Estella")],
                FakeClient(bad, CHECK_MATCH))
            self.assertEqual(summary["rejected_grounding"], 1)
            self.assertNotIn("detail", record)
            self.assertEqual(record["detail_info"]["verdict"], "rejected_grounding")

    def test_check_mismatch_rejected(self):
        with TemporaryDirectory() as folder:
            mismatch = {"verdict": "mismatch", "reason": "bịa số tờ"}
            summary, record = self.run_describe(
                folder, [_record("s06.pdf", "HỢP ĐỒNG S06 bản vẽ kết cấu Estella")],
                FakeClient(DESC, mismatch))
            self.assertEqual(summary["rejected_mismatch"], 1)
            self.assertNotIn("detail", record)
            self.assertEqual(record["detail_info"]["check_reason"], "bịa số tờ")

    def test_check_uncertain_accepts_with_flag(self):
        with TemporaryDirectory() as folder:
            uncertain = {"verdict": "uncertain", "reason": "thiếu căn cứ"}
            summary, record = self.run_describe(
                folder, [_record("s06.pdf", "HỢP ĐỒNG S06 bản vẽ kết cấu Estella")],
                FakeClient(DESC, uncertain))
            self.assertEqual(summary["uncertain"], 1)
            self.assertEqual(record["detail"], DESC["description"])
            self.assertEqual(record["detail_info"]["verdict"], "uncertain")

    def test_no_check_marks_unchecked(self):
        with TemporaryDirectory() as folder:
            summary, record = self.run_describe(
                folder, [_record("s06.pdf", "HỢP ĐỒNG S06 bản vẽ kết cấu Estella")],
                FakeClient(DESC, CHECK_MATCH), no_check=True)
            self.assertEqual(summary["unchecked"], 1)
            self.assertEqual(summary["llm_calls"], 1)
            self.assertEqual(record["detail_info"]["verdict"], "unchecked")

    def test_low_quality_jsonl_reloads_real_file(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "raw"
            root.mkdir()
            real = root / "bp.qml"
            real.write_text("NỘI DUNG FILE THẬT", encoding="utf-8")
            record_in = _record(
                "bp.qml", "mÆt b»ng kÕt cÊu", "PHOØNG KEÅT COÁU MAËT BAÈNG",
                "TRAÀN THIÊN ĐÀNG", status="ERROR", file_path=str(real))
            fresh = {"description": "Bản vẽ mặt bằng kết cấu.",
                     "keywords": ["mặt bằng"], "quotes": ["NỘI DUNG FILE THẬT"]}
            client = FakeClient(fresh, CHECK_MATCH)
            fake_extract = ([{"content": "NỘI DUNG FILE THẬT"}], None, "đã đọc", "SUCCESS", True)
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [record_in])
            output = Path(folder) / "copy.jsonl"
            with patch.object(FileDescriber, "_ensure_client", return_value=client), \
                    patch("core.readers.registry.extract",
                          return_value=fake_extract) as extract:
                summary = describe_files(silver, out=output, raw_root=root)
            record = _read_jsonl(output)[0]
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(summary["reload_ok"], 1)
            extract.assert_called_once()
            self.assertEqual(record["detail_info"]["source"], "file")
            prompt = json.loads(client.payloads[0]["messages"][1]["content"])
            self.assertIn("NỘI DUNG FILE THẬT", prompt["source"])

    def test_llm_unavailable_skips_record(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [_record("s06.pdf", "HỢP ĐỒNG S06")])
            output = Path(folder) / "copy.jsonl"
            with patch.object(FileDescriber, "_ensure_client", return_value=None):
                summary = describe_files(silver, out=output)
            record = _read_jsonl(output)[0]
            self.assertEqual(summary["skipped"], 1)
            self.assertEqual(summary["llm_calls"], 0)
            self.assertNotIn("detail", record)
            self.assertNotIn("detail_info", record)

    def test_in_place_updates_source(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [_record("s06.pdf", "HỢP ĐỒNG S06 bản vẽ kết cấu Estella")])
            with patch.object(FileDescriber, "_ensure_client",
                              return_value=FakeClient(DESC, CHECK_MATCH)):
                summary = describe_files(silver)
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(_read_jsonl(silver)[0]["detail"], DESC["description"])


if __name__ == "__main__":
    unittest.main()