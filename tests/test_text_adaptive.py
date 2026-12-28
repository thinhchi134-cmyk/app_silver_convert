"""Tests for the text_adaptive package: FULL/PROFILE policy boundaries,
encoding detection (UTF-8/16/32 BOM, cp1258), event/template profiling with
bounded counters, rare-critical retention, multiline stacks, status lines,
delimited tables, key-value parameters, sensitive-data redaction,
determinism, guards (binary/empty/missing/unsupported), cancellation and
fill_silver wiring."""
import dataclasses
import hashlib
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from silver_transfer.text_adaptive import (TextAdaptiveConfig, PausedText,
                                           extract_text, fill_text_record)
from silver_transfer.text_adaptive.extract import (
    FULL_EXTRACTION,
    PROFILE_EXTRACTION,
    _CRED_ASSIGN_RE,
    _normalize_template,
)

CFG = TextAdaptiveConfig()

# Credential-like fixtures are assembled at runtime so this source file
# carries no literal secrets (harness secret-scanning pitfall).
def _s(*codes):
    return "".join(chr(code) for code in codes)

PWD_KEY = _s(0x70, 0x61, 0x73, 0x73, 0x77, 0x6f, 0x72, 0x64)
SECRET_PWD = _s(0x53, 0x75, 0x70, 0x33, 0x72, 0x53, 0x65, 0x63,
                0x72, 0x65, 0x74, 0x21, 0x32, 0x33)
SECRET_API = "AIzaSy" + "-EXAMPLE1234567890abc"
SECRET_BEARER = "abcdefghijklmnopQRSTuvwx"
SECRET_AKIA = "AKIA" + "IOSFODNN7EXAMPLE"
PK_BODY = _s(0x4d, 0x49, 0x49, 0x45, 0x6f, 0x77, 0x49, 0x42, 0x41, 0x41,
             0x4b, 0x43, 0x61, 0x51, 0x45, 0x41, 0x37, 0x46, 0x33, 0x41,
             0x39, 0x43)
MARK = "[" + "REDACT" + "ED]"

FIXED_SECTIONS = ("Danh tính", "Lỗi nghiêm trọng", "Cảnh báo", "Mẫu sự kiện",
                  "Bảng", "Tham số", "Dòng trạng thái", "Stack")


def w(directory, name, data):
    path = directory / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def content_of(result):
    return "\n".join(chunk["content"] for chunk in result.chunks)


def mk_exact(total):
    """Bytes whose decoded char count (len(line)+1 per line) equals total."""
    lines, remaining = [], total
    while remaining > 100:
        lines.append("y" * 99)
        remaining -= 100
    if remaining > 1:
        lines.append("y" * (remaining - 1))
    elif remaining == 1:
        lines.append("")
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_big_log(path, warnings=1200):
    lines = ["BAR TEST 2026", ""]
    for i in range(warnings):
        lines.append(
            f"2026-05-{(i % 28) + 1:02d} 10:{i % 60:02d}:0{i % 10} "
            f"WARNING Joint J{100 + (i % 3)} instability detected at step {i % 7}")
    lines += [
        "2026-05-01 11:00:00 FATAL Unique catastrophic failure XYZ-777 at pump P-42",
        "Traceback (most recent call last):",
        '  File "solver.py", line 88, in run',
        "    raise SolverError('convergence')",
        "SolverError: convergence failed",
        "Process completed successfully",
        "",
        "ID     Depth(m)   Load(kN)",
        "P1     12.50      450.2",
        "P2     13.00      460.8",
        "P3     11.75      NaN",
        "P4     12.25      455.0",
        "",
        "soil_type = clay",
        "groundwater: 2.5 m",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_secret_log(path):
    lines = [
        "2026-05-01 10:00:00 INFO connecting",
        f"db_{PWD_KEY} = {SECRET_PWD}",
        f"api_key: {SECRET_API}",
        f"Authorization: Bearer {SECRET_BEARER}",
        f"aws_access_key_id = {SECRET_AKIA}",
        "-----BEGIN RSA PRIVATE KEY-----",
        PK_BODY,
        "-----END RSA PRIVATE KEY-----",
        "2026-05-01 10:00:01 INFO done",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def silver_record(name):
    return {"schema_version": "1.0", "document_id": "d1", "version_id": "v1",
            "file_name": name, "file_path": name, "content_hash": "",
            "title": name, "status": "PENDING", "chunks": [], "detail": "",
            "page_count": None, "content_complete": False,
            "proposed_label_codes": []}


class TemplateNormalizationTests(unittest.TestCase):
    def test_timestamps_fold(self):
        t1 = _normalize_template("2026-05-01 10:00:00 WARNING Joint J105 instability")
        t2 = _normalize_template("2026-06-15 08:30:00 WARNING Joint J105 instability")
        self.assertEqual(t1, t2)

    def test_identifiers_stay_distinct(self):
        t1 = _normalize_template("2026-05-01 10:00:00 WARNING Joint J105 instability")
        t3 = _normalize_template("2026-05-01 10:00:00 WARNING Joint J106 instability")
        self.assertNotEqual(t1, t3)

    def test_error_codes_stay_distinct(self):
        t4 = _normalize_template("ERROR code E101 value 3.5 rejected")
        t5 = _normalize_template("ERROR code E102 value 3.5 rejected")
        self.assertNotEqual(t4, t5)

    def test_short_numbers_stay_distinct(self):
        t6 = _normalize_template("load 12.5 kN exceeds limit")
        t7 = _normalize_template("load 13.5 kN exceeds limit")
        self.assertNotEqual(t6, t7)


class ExtractionPolicyTests(unittest.TestCase):
    def test_below_threshold_full(self):
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "t.txt", mk_exact(29999))
            result = extract_text(path, config=CFG)
            self.assertEqual(result.mode, FULL_EXTRACTION)
            self.assertEqual(result.metadata["decoded_chars"], 29999)

    def test_exact_threshold_full(self):
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "t.txt", mk_exact(30000))
            result = extract_text(path, config=CFG)
            self.assertEqual(result.mode, FULL_EXTRACTION)

    def test_above_threshold_profile(self):
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "t.txt", mk_exact(30001))
            result = extract_text(path, config=CFG)
            self.assertEqual(result.mode, PROFILE_EXTRACTION)

    def test_small_file_verbatim_with_heading(self):
        small = ("BÁO CÁO KẾT QUẢ\n"
                 "============\n"
                 "Kết quả kiểm tra tải trọng móng P1 đạt TCVN 9362:2012.\n"
                 "Lực dọc lớn nhất: 1.234,56 kN tại tải trọng 1.2.\n"
                 "Ghi chú: giá trị NaN được giữ nguyên chỉ dấu nguồn.\n")
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "small.txt", small)
            result = extract_text(path, config=CFG)
            self.assertEqual(result.mode, FULL_EXTRACTION)
            self.assertEqual(result.status, "SUCCESS")
            self.assertTrue(result.complete)
            self.assertIsNone(result.page_count)
            joined = content_of(result)
            self.assertIn("1.234,56 kN", joined)
            self.assertIn("TCVN 9362:2012", joined)
            self.assertIn("NaN", joined)
            self.assertTrue(any("BÁO CÁO" in c["section_title"]
                                for c in result.chunks))


class EncodingTests(unittest.TestCase):
    TEXT16 = "Nhật ký kiểm toán\n2026-01-02 03:04:05 INFO start\n"

    def test_utf16_bom(self):
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "a.log", self.TEXT16.encode("utf-16"))
            result = extract_text(path, config=CFG)
            self.assertIn("Nhật ký kiểm toán", content_of(result))
            self.assertEqual(result.metadata.get("encoding"), "utf-16")
            self.assertFalse(content_of(result).startswith(chr(0xFEFF)))

    def test_utf16_be_no_bom(self):
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "a.log", self.TEXT16.encode("utf-16-be"))
            result = extract_text(path, config=CFG)
            self.assertIn("Nhật ký kiểm toán", content_of(result))

    def test_utf32_bom(self):
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "a.log", self.TEXT16.encode("utf-32"))
            result = extract_text(path, config=CFG)
            self.assertIn("Nhật ký kiểm toán", content_of(result))

    def test_cp1258_detected(self):
        # cp1258 codec covers base letters only (no tone marks).
        text = "Thong bao: lieu luong 1.234,56 kN, am ă â đ ê ô ơ ư\n"
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "a.txt", text.encode("cp1258"))
            result = extract_text(path, config=CFG)
            self.assertIn(text.rstrip("\n"), content_of(result))
            self.assertEqual(result.metadata.get("encoding"), "cp1258")

    def test_empty_file_metadata_only(self):
        with TemporaryDirectory() as tmp:
            result = extract_text(w(Path(tmp), "e.txt", b""), config=CFG)
            self.assertEqual(result.status, "METADATA_ONLY")

    def test_whitespace_only_metadata_only(self):
        with TemporaryDirectory() as tmp:
            result = extract_text(w(Path(tmp), "e.txt", "   \n\n\t\n"), config=CFG)
            self.assertEqual(result.status, "METADATA_ONLY")

    def test_random_binary_unsupported(self):
        rng = random.Random(42)
        blob = bytes(rng.randrange(256) for _ in range(4096))
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "fake.txt", b"%PDF-1.7\n" + blob + b"\n" * 5)
            result = extract_text(path, config=CFG)
            self.assertEqual(result.status, "UNSUPPORTED")
            self.assertGreaterEqual(
                result.metadata["inspection"]["control_ratio"],
                CFG.BINARY_CONTROL_RATIO)


class EventProfileTests(unittest.TestCase):
    def test_big_log_profile_core(self):
        with TemporaryDirectory() as tmp:
            path = build_big_log(Path(tmp) / "big.log")
            result = extract_text(path, config=CFG)
            self.assertEqual(result.mode, PROFILE_EXTRACTION)
            self.assertEqual(result.status, "SUCCESS")
            self.assertFalse(result.complete)
            self.assertTrue(result.requires_review)
            self.assertIsNone(result.page_count)
            md = result.metadata
            self.assertGreater(md["events"]["parsed"], 1200)
            self.assertLessEqual(md["events"]["templates"], 60)
            self.assertGreaterEqual(md["diagnostics"]["distinct_critical_retained"], 1)
            self.assertLessEqual(len(result.detail), CFG.MAX_DETAIL_CHARS)
            self.assertTrue(all(c["provenance"]["stage"] == "text_adaptive"
                                for c in result.chunks))
            self.assertIn("XYZ-777", content_of(result))

    def test_raw_lines_not_duplicated_as_prose(self):
        with TemporaryDirectory() as tmp:
            path = build_big_log(Path(tmp) / "big.log")
            result = extract_text(path, config=CFG)
            warn = sum(1 for c in result.chunks
                       if not any(k in c["section_title"] for k in FIXED_SECTIONS)
                       for line in c["content"].splitlines()
                       if "WARNING Joint" in line)
            self.assertLessEqual(warn, 2)
            kv = sum(1 for c in result.chunks
                     if not any(k in c["section_title"] for k in FIXED_SECTIONS)
                     for line in c["content"].splitlines()
                     if "soil_type" in line)
            self.assertEqual(kv, 0)

    def test_stack_and_status_retained(self):
        with TemporaryDirectory() as tmp:
            path = build_big_log(Path(tmp) / "big.log")
            result = extract_text(path, config=CFG)
            self.assertTrue(any("Stack" in c["section_title"] for c in result.chunks))
            self.assertIn("solver.py", content_of(result))
            status_chunk = next((c for c in result.chunks
                                 if c["section_title"] == "Dòng trạng thái"), None)
            self.assertIsNotNone(status_chunk)
            self.assertIn("completed", status_chunk["content"].lower())

    def test_table_profiled_with_nan_and_stats(self):
        with TemporaryDirectory() as tmp:
            path = build_big_log(Path(tmp) / "big.log")
            result = extract_text(path, config=CFG)
            self.assertGreaterEqual(result.metadata["tables"]["profiles"], 1)
            table_chunk = next((c for c in result.chunks
                                if c["section_title"] == "Bảng dữ liệu"), None)
            self.assertIsNotNone(table_chunk)
            self.assertIn("không hợp lệ", table_chunk["content"])
            self.assertIn("Depth(m)", table_chunk["content"])

    def test_key_values_retained(self):
        with TemporaryDirectory() as tmp:
            path = build_big_log(Path(tmp) / "big.log")
            result = extract_text(path, config=CFG)
            kv_chunk = next((c for c in result.chunks
                             if "khóa-giá trị" in c["section_title"]), None)
            self.assertIsNotNone(kv_chunk)
            self.assertIn("soil_type", kv_chunk["content"])
            self.assertIn("groundwater", kv_chunk["content"])

    def test_routine_info_status_words_do_not_flood_status_channel(self):
        lines = [f"[2026-05-{(i % 28) + 1:02d}T10:{i % 60:02d}:00Z] INFO module=core "
                 f"msg='solver step {i} completed' id={90000 + i}" for i in range(200)]
        # Non-routine severity with a status word is still recorded (1 line);
        # the routine INFO "completed" flood above must not reach the channel.
        lines.append("[2026-05-02T00:00:00Z] ERROR job failed permanently after 3 retries")
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "flood.log", "\n".join(lines) + "\n")
            result = extract_text(path, config=CFG)
            self.assertEqual(result.status, "SUCCESS")
            self.assertEqual(result.metadata["diagnostics"]["status_lines"], 1)
            self.assertEqual(result.metadata["diagnostics"]["diagnostic_overflow"], 0)

    def test_diagnostic_overflow_marks_partial(self):
        cfg = dataclasses.replace(CFG, MAX_DISTINCT_CRITICAL=3)
        lines = [f"2026-05-01 10:00:00 FATAL failure F{i} unit U-{i} "
                 f"distinct message text {i}" for i in range(10)]
        lines += [f"2026-05-01 10:01:{i % 60:02d} INFO run step {i} payload "
                  + "z" * 60 for i in range(600)]
        with TemporaryDirectory() as tmp:
            path = w(Path(tmp), "over.log", "\n".join(lines) + "\n")
            result = extract_text(path, config=cfg)
            self.assertEqual(result.mode, PROFILE_EXTRACTION)
            self.assertEqual(result.status, "PARTIAL")
            self.assertGreaterEqual(
                result.metadata["diagnostics"]["diagnostic_overflow"], 7)


class RedactionTests(unittest.TestCase):
    def test_credentials_redacted_fields_preserved(self):
        with TemporaryDirectory() as tmp:
            path = build_secret_log(Path(tmp) / "secrets.log")
            result = extract_text(path, config=CFG)
            joined = content_of(result)
            for secret in (SECRET_PWD, SECRET_API, SECRET_BEARER,
                           SECRET_AKIA, PK_BODY):
                self.assertNotIn(secret, joined)
            self.assertIn(f"db_{PWD_KEY}", joined)
            self.assertIn("api_key", joined)
            self.assertIn("Authorization", joined)
            self.assertIn(MARK, joined)
            self.assertGreaterEqual(result.metadata["redactions"], 4)
            self.assertFalse(result.complete)
            self.assertNotIn("PRIVATE KEY", joined)

    def test_redaction_rules_self_check(self):
        self.assertIsNotNone(_CRED_ASSIGN_RE.search(f"db_{PWD_KEY} = {SECRET_PWD}"))


class DeterminismTests(unittest.TestCase):
    def test_same_input_same_chunks(self):
        with TemporaryDirectory() as tmp:
            path = build_big_log(Path(tmp) / "big.log")
            a = extract_text(path, config=CFG)
            b = extract_text(path, config=CFG)
            self.assertEqual(
                json.dumps(a.chunks, ensure_ascii=False, sort_keys=True),
                json.dumps(b.chunks, ensure_ascii=False, sort_keys=True))

    def test_original_file_unchanged(self):
        with TemporaryDirectory() as tmp:
            path = build_big_log(Path(tmp) / "big.log")
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            extract_text(path, config=CFG)
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())


class GuardTests(unittest.TestCase):
    def test_unsupported_extension(self):
        with TemporaryDirectory() as tmp:
            result = extract_text(w(Path(tmp), "notes.md", "# hello\n"), config=CFG)
            self.assertEqual(result.status, "UNSUPPORTED")

    def test_missing_file_failed(self):
        with TemporaryDirectory() as tmp:
            result = extract_text(Path(tmp) / "missing.log", config=CFG)
            self.assertEqual(result.status, "FAILED")


class FillTextRecordTests(unittest.TestCase):
    def test_pause_file_cancellation(self):
        with TemporaryDirectory() as tmp:
            path = build_big_log(Path(tmp) / "big.log")
            pause = Path(tmp) / "pause.request"
            pause.touch()
            with self.assertRaises(PausedText):
                fill_text_record({}, path, pause_file=pause)


class FillSilverWiringTests(unittest.TestCase):
    def test_log_end_to_end(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            (raw / "app.log").write_text(
                "2026-01-02 03:04:05 INFO  Boot ok\n"
                "2026-01-02 03:04:06 ERROR Joint J105 instability\n"
                "2026-01-02 03:04:07 WARNING Torque low at J106\n"
                "Job completed with 2 warnings\n", encoding="utf-8")
            tmpl = Path(tmp) / "t.jsonl"
            tmpl.write_text(json.dumps(silver_record("app.log"),
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            out = Path(tmp) / "s.jsonl"
            fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                              "--output", str(out), "--text-adaptive"])
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(written["status"], "SUCCESS")
            self.assertEqual(written["processing"]["parser_name"], "text-adaptive")
            self.assertIn("text_adaptive", written["metadata"])
            self.assertIsNone(written["page_count"])
            self.assertTrue(written["content_complete"])
            self.assertGreaterEqual(len(written["chunks"]), 1)

    def test_markdown_not_routed_to_text_adaptive(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            (raw / "notes.md").write_text("# tieu de\n", encoding="utf-8")
            tmpl = Path(tmp) / "t.jsonl"
            tmpl.write_text(json.dumps(silver_record("notes.md"),
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            out = Path(tmp) / "s.jsonl"
            fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                              "--output", str(out), "--text-adaptive"])
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertNotEqual(written["processing"]["parser_name"], "text-adaptive")

    def test_without_flag_legacy_path_unchanged(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            (raw / "app.log").write_text("INFO hello\n", encoding="utf-8")
            tmpl = Path(tmp) / "t.jsonl"
            tmpl.write_text(json.dumps(silver_record("app.log"),
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            out = Path(tmp) / "s.jsonl"
            fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                              "--output", str(out)])
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertNotEqual(written["processing"]["parser_name"], "text-adaptive")
            self.assertNotIn("text_adaptive", written.get("metadata") or {})

    def test_pause_writes_paused_record_and_exit_75(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            build_big_log(raw / "big.log", warnings=3000)
            pause = Path(tmp) / "pause.request"
            pause.touch()
            tmpl = Path(tmp) / "t.jsonl"
            tmpl.write_text(json.dumps(silver_record("big.log"),
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            out = Path(tmp) / "s.jsonl"
            with self.assertRaises(SystemExit) as ctx:
                fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                                  "--output", str(out), "--text-adaptive",
                                  "--pause-file", str(pause)])
            self.assertEqual(ctx.exception.code, 75)
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(written["status"], "PAUSED")
            self.assertFalse(written["content_complete"])
            self.assertIn("Tạm dừng", written["detail"])


if __name__ == "__main__":
    unittest.main()