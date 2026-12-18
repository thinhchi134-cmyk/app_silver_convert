"""Unit tests cho tools/bench_ocr.py (Phase 00B).

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
Không cần OCR engine: các test metrics/GT/resume dùng fake object hoặc tempfile.
"""
import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import bench_ocr  # noqa: E402


def write_jsonl(path: Path, records) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                    encoding="utf-8")
    return path


class NormalizeTests(unittest.TestCase):
    def test_normalize_text_nfc_and_whitespace(self):
        self.assertEqual(bench_ocr.normalize_text("  a\u0301  b "), "á b")

    def test_fold_diacritics_vietnamese(self):
        self.assertEqual(bench_ocr.fold_diacritics("ĐẲNG KÝ"), "dang ky")
        self.assertEqual(bench_ocr.fold_diacritics("GIA"), "gia")

    def test_edit_distance_known_values(self):
        self.assertEqual(bench_ocr.edit_distance("abc", "abc"), 0)
        self.assertEqual(bench_ocr.edit_distance("kitten", "sitting"), 3)
        self.assertEqual(bench_ocr.edit_distance("", "abcd"), 4)
        self.assertEqual(bench_ocr.edit_distance("abcd", ""), 4)

    def test_cer_known_value(self):
        self.assertAlmostEqual(bench_ocr.cer("abcd", "abxd"), 0.25)
        self.assertEqual(bench_ocr.cer("abcd", "abcd"), 0.0)

    def test_cer_empty_ref_is_none_not_zero(self):
        self.assertIsNone(bench_ocr.cer("", "noi dung"))
        self.assertIsNone(bench_ocr.cer("   ", "noi dung"))

    def test_wer_known_values(self):
        self.assertAlmostEqual(bench_ocr.wer("a b c", "a b d"), 1 / 3)
        self.assertEqual(bench_ocr.wer("a b", "a b"), 0.0)
        self.assertAlmostEqual(bench_ocr.wer("a b", "a b c d"), 1.0)  # 2 chèn / 2 token
        self.assertIsNone(bench_ocr.wer("", "x"))

    def test_exact_match_ignores_case_and_diacritics(self):
        self.assertFalse(bench_ocr.exact_match("ABC", "abc"))
        self.assertFalse(bench_ocr.exact_match("đáng", "dang"))
        self.assertTrue(bench_ocr.exact_match("  a   b ", "a b"))

    def test_cer_wer_empty_prediction(self):
        # Dự đoán rỗng với ref khác rỗng: lỗi tối đa 1.0, KHÔNG phải None
        self.assertAlmostEqual(bench_ocr.cer("abcd", ""), 1.0)
        self.assertAlmostEqual(bench_ocr.wer("a b c", ""), 1.0)
        self.assertFalse(bench_ocr.exact_match("abcd", ""))

    def test_vietnamese_nfc_normalization(self):
        import unicodedata
        nfd = unicodedata.normalize("NFD", "Hiệu quản")
        nfc = "Hiệu quản"
        self.assertNotEqual(nfd, nfc)  # hai dạng byte khác nhau
        self.assertEqual(bench_ocr.normalize_text(nfd), nfc)          # harness ép về NFC
        self.assertEqual(bench_ocr.normalize_text("  Hiệu   quản "), "Hiệu quản")
        # so không dấu phải khớp chữ chỉ khác dấu (NFD hay NFC cũng thế)
        self.assertEqual(bench_ocr.fold_diacritics(unicodedata.normalize("NFD", "Đẳng cấp")),
                         bench_ocr.fold_diacritics("Dang cap"))


class GeometryTests(unittest.TestCase):
    def test_box_iou(self):
        self.assertAlmostEqual(bench_ocr.box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(bench_ocr.box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        # giao 4x10=40, hợp 100+100-40=160
        self.assertAlmostEqual(bench_ocr.box_iou([0, 0, 10, 10], [6, 0, 16, 10]), 0.25)

    def test_polygon_bounds(self):
        self.assertEqual(bench_ocr.polygon_bounds([[3, 4], [1, 2], [5, 9]]), [1, 2, 5, 9])
        self.assertIsNone(bench_ocr.polygon_bounds([[1, 2]]))
        self.assertIsNone(bench_ocr.polygon_bounds("không phải điểm"))
        self.assertIsNone(bench_ocr.polygon_bounds([[1], [2, 3], [4, 5]]))

    def test_match_boxes_perfect_and_disjoint(self):
        self.assertEqual(bench_ocr.match_boxes([[0, 0, 10, 10]], [[0, 0, 10, 10]]), (1, 0, 0))
        self.assertEqual(bench_ocr.match_boxes([[0, 0, 10, 10]], [[50, 50, 60, 60]]), (0, 1, 1))

    def test_match_boxes_greedy_no_double_use(self):
        # 2 pred cùng overlapping 1 gt -> chỉ 1 tp, 1 fp, 0 fn
        boxes_p = [[0, 0, 10, 10], [1, 1, 11, 11]]
        self.assertEqual(bench_ocr.match_boxes(boxes_p, [[0, 0, 10, 10]]), (1, 1, 0))

    def test_match_boxes_threshold(self):
        # IoU = 0.25 < 0.5 -> không khớp
        self.assertEqual(bench_ocr.match_boxes([[0, 0, 10, 10]], [[6, 0, 16, 10]], 0.5), (0, 1, 1))
        self.assertEqual(bench_ocr.match_boxes([[0, 0, 10, 10]], [[6, 0, 16, 10]], 0.2), (1, 0, 0))


class LatencyTests(unittest.TestCase):
    def test_empty_list_all_none(self):
        stats = bench_ocr.latency_stats([])
        self.assertEqual(stats, {"n": 0, "min": None, "max": None, "mean": None,
                                 "median": None, "p90": None, "p95": None})

    def test_known_values_p95_nearest_rank(self):
        stats = bench_ocr.latency_stats([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["min"], 1.0)
        self.assertEqual(stats["max"], 4.0)
        self.assertEqual(stats["mean"], 2.5)
        self.assertEqual(stats["median"], 2.5)
        self.assertEqual(stats["p90"], 4.0)  # ceil(0.90*4)-1 = index 3
        self.assertEqual(stats["p95"], 4.0)  # ceil(0.95*4)-1 = index 3

    def test_small_n_percentile_artifact_needs_parent_sample(self):
        # warm (n=19) p95 hội tụ về max; overall (n=20) p95 là giá trị lớn thứ 2 —
        # artifact mẫu nhỏ theo nearest-rank, KHÔNG đổi cách tính
        overall = [float(i) for i in range(1, 21)]           # 1..20
        warm = overall[:-1]                                   # bỏ max (mục cold)
        self.assertEqual(bench_ocr.latency_stats(overall)["p95"], 19.0)
        self.assertEqual(bench_ocr.latency_stats(warm)["p95"], 19.0)
        self.assertGreaterEqual(bench_ocr.latency_stats(warm)["p95"],
                                bench_ocr.latency_stats(overall)["p90"])


class GtFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_load_gt_valid_minimal_record(self):
        gt = write_jsonl(self.root / "gt.jsonl",
                         [{"id": "A-1", "path": "a/b.jpg", "transcription": "NOI DUNG"}])
        index, issues = bench_ocr.load_gt(gt)
        self.assertEqual(issues, [])
        self.assertIn("a/b.jpg", index)

    def test_load_gt_casefolded_key(self):
        gt = write_jsonl(self.root / "gt.jsonl",
                         [{"id": "A-1", "path": "DuAn\\A.JPG", "transcription": "X"}])
        index, _ = bench_ocr.load_gt(gt)
        self.assertIn("duan/a.jpg", index)

    def test_load_gt_pdf_page_key(self):
        gt = write_jsonl(self.root / "gt.jsonl",
                         [{"id": "A-2", "path": "ho so.pdf", "page": 2, "transcription": "X"}])
        index, issues = bench_ocr.load_gt(gt)
        self.assertEqual(issues, [])
        self.assertIn("ho so.pdf#2", index)

    def test_load_gt_invalid_records_reported_and_skipped(self):
        records = [
            {"path": "a.jpg", "transcription": "X"},                       # thiếu id
            {"id": "B", "path": "b.jpg", "transcription": "   "},          # rỗng
            {"id": "C", "path": "c.jpg"},                                   # thiếu text
            {"id": "D", "path": "d.jpg", "transcription": "OK"},            # hợp lệ
            {"id": "E", "path": "e.jpg", "transcription": "OK", "page": 0}, # page sai
            {"id": "F", "path": "f.jpg", "transcription": "OK", "sha256": "XYZ"},
        ]
        gt = write_jsonl(self.root / "gt.jsonl", records)
        index, issues = bench_ocr.load_gt(gt)
        self.assertEqual(list(index), ["d.jpg"])
        self.assertTrue(issues)
        self.assertTrue(any("id" in i for i in issues))
        self.assertTrue(any("page" in i for i in issues))
        self.assertTrue(any("sha256" in i for i in issues))

    def test_load_gt_duplicate_key(self):
        gt = write_jsonl(self.root / "gt.jsonl", [
            {"id": "A", "path": "x.jpg", "transcription": "1"},
            {"id": "B", "path": "X.JPG", "transcription": "2"},
        ])
        index, issues = bench_ocr.load_gt(gt)
        self.assertEqual(len(index), 1)
        self.assertTrue(any("trùng key" in i for i in issues))

    def test_load_gt_bad_json_line(self):
        (self.root / "gt.jsonl").write_text("{không phải json}\n", encoding="utf-8")
        index, issues = bench_ocr.load_gt(self.root / "gt.jsonl")
        self.assertEqual(index, {})
        self.assertTrue(issues)

    def test_validate_record_lines_rules(self):
        issues = bench_ocr.validate_record({
            "id": "A", "path": "a.jpg",
            "lines": [{"text": ""}, {"text": "OK", "order": 1}, {"text": "OK2", "order": 1},
                      {"text": "OK3", "box": [5, 5, 1, 1]},
                      {"text": "OK4", "polygon": [[1, 2]]}],
        }, 1)
        self.assertTrue(any("text" in i for i in issues))
        self.assertTrue(any("trùng" in i for i in issues))
        self.assertTrue(any("box" in i for i in issues))
        self.assertTrue(any("polygon" in i for i in issues))

    def test_validate_record_empty_sha256_allowed(self):
        issues = bench_ocr.validate_record(
            {"id": "A", "path": "a.jpg", "transcription": "X", "sha256": ""}, 1)
        self.assertEqual(issues, [])

    def test_validate_gt_file_with_images_root(self):
        from PIL import Image
        img = self.root / "src" / "a.jpg"
        img.parent.mkdir()
        Image.new("RGB", (100, 80), "white").save(img)
        import hashlib
        sha = hashlib.sha256(img.read_bytes()).hexdigest()
        gt = write_jsonl(self.root / "gt.jsonl", [
            {"id": "A", "path": "a.jpg", "transcription": "X", "sha256": sha,
             "lines": [{"text": "X", "box": [0, 0, 50, 50]}]},
        ])
        self.assertEqual(bench_ocr.validate_gt_file(gt, self.root / "src"), [])
        # polygon vượt khung
        gt2 = write_jsonl(self.root / "gt2.jsonl", [
            {"id": "A", "path": "a.jpg", "transcription": "X",
             "lines": [{"text": "X", "polygon": [[0, 0], [200, 0], [200, 50]]}]},
        ])
        issues = bench_ocr.validate_gt_file(gt2, self.root / "src")
        self.assertTrue(any("vượt khung" in i for i in issues))


class CollectItemsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        (self.root / "sub").mkdir()
        (self.root / "sub" / "B.JPG").write_bytes(b"x")
        (self.root / "a.png").write_bytes(b"x")
        (self.root / "ghi chu.txt").write_bytes(b"x")  # không phải đuôi ảnh

    def test_relative_casefolded_keys_and_sort(self):
        items = bench_ocr.collect_items(self.root, False, set(bench_ocr.IMAGE_EXTS), 0)
        keys = [i.key for i in items]
        self.assertEqual(keys, ["a.png", "sub/b.jpg"])
        self.assertTrue(all(i.kind == "image" for i in items))

    def test_limit_takes_first_n_sorted(self):
        items = bench_ocr.collect_items(self.root, False, set(bench_ocr.IMAGE_EXTS), 1)
        self.assertEqual([i.key for i in items], ["a.png"])

    def test_single_file_source(self):
        items = bench_ocr.collect_items(self.root / "a.png", False, set(bench_ocr.IMAGE_EXTS), 0)
        self.assertEqual([i.key for i in items], ["a.png"])

    def test_include_pdf_scan_pages_only(self):
        import pymupdf
        doc = pymupdf.open()
        doc.new_page()                              # trang 1: scan (không chữ)
        doc.new_page().insert_text((72, 72), "chữ nhúng")  # trang 2: có chữ -> loại
        pdf = self.root / "scan.pdf"
        doc.save(pdf)
        doc.close()
        items = bench_ocr.collect_items(self.root, True, set(bench_ocr.IMAGE_EXTS), 0)
        pdf_items = [i for i in items if i.kind == "pdf_page"]
        self.assertEqual([i.page for i in pdf_items], [1])
        self.assertEqual(pdf_items[0].key, "scan.pdf#1")

    def test_exclude_pdf_when_not_included(self):
        (self.root / "x.pdf").write_bytes(b"%PDF-1.4")
        items = bench_ocr.collect_items(self.root, False, set(bench_ocr.IMAGE_EXTS), 0)
        self.assertFalse(any(i.kind == "pdf_page" for i in items))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_load_completed_missing_file(self):
        self.assertEqual(bench_ocr.load_completed(self.root / "none.jsonl", False), set())

    def test_load_completed_includes_errors_by_default(self):
        f = write_jsonl(self.root / "per_image.jsonl", [
            {"key": "a", "status": "ok"},
            {"key": "b", "status": "error"},
        ])
        self.assertEqual(bench_ocr.load_completed(f, False), {"a", "b"})
        self.assertEqual(bench_ocr.load_completed(f, True), {"a"})

    def test_load_completed_skips_bad_lines(self):
        f = self.root / "per_image.jsonl"
        f.write_text('{"key": "a", "status": "ok"}\nbroken\n', encoding="utf-8")
        self.assertEqual(bench_ocr.load_completed(f, False), {"a"})

    def test_load_per_image_last_record_wins(self):
        f = write_jsonl(self.root / "per_image.jsonl", [
            {"key": "a", "status": "error"},
            {"key": "b", "status": "ok"},
            {"key": "a", "status": "ok", "rows": 3},
        ])
        records = bench_ocr.load_per_image(f)
        self.assertEqual([r["key"] for r in records], ["a", "b"])
        self.assertEqual(records[0]["status"], "ok")


class RunBenchmarkTests(unittest.TestCase):
    """run_benchmark với fake OCR: cách ly lỗi, ghi artifact đúng."""

    class FakeOCR:
        def __init__(self):
            self.calls = []

        def image(self, path):
            self.calls.append(path)
            if path.name == "bad.jpg":
                raise RuntimeError("OCR hỏng")
            return [{"content": "NỘI DUNG", "provenance": {"stage": "ocr", "bbox": [0, 0, 10, 10]}}]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        (self.root / "good.jpg").write_bytes(b"x")
        (self.root / "bad.jpg").write_bytes(b"x")
        self.items = [
            bench_ocr.Item(key="bad.jpg", path=self.root / "bad.jpg", kind="image"),
            bench_ocr.Item(key="good.jpg", path=self.root / "good.jpg", kind="image"),
        ]

    def test_error_isolated_and_artifacts_written(self):
        out = self.root / "out"
        out.mkdir()
        stats = bench_ocr.run_benchmark(self.items, self.FakeOCR(), None, out, ["pdf_page"])
        self.assertEqual([s["status"] for s in stats], ["error", "ok"])
        per_image = bench_ocr.load_per_image(out / "per_image.jsonl")
        self.assertEqual([r["key"] for r in per_image], ["bad.jpg", "good.jpg"])
        errors = [json.loads(line) for line in
                  (out / "errors.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["key"], "bad.jpg")
        self.assertIn("traceback", errors[0])
        raw = [json.loads(line) for line in
               (out / "raw_ocr.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual([r["key"] for r in raw], ["good.jpg"])
        self.assertEqual(per_image[1]["rows"], 1)
        self.assertGreaterEqual(per_image[1]["seconds"], 0.0)

    def test_resume_skips_done_and_retry_errors(self):
        out = self.root / "out"
        out.mkdir()
        bench_ocr.run_benchmark(self.items, self.FakeOCR(), None, out, ["pdf_page"])
        good_only = self.items[1:]
        stats = bench_ocr.run_benchmark(good_only, self.FakeOCR(), None, out, ["pdf_page"])
        self.assertEqual(stats, [])  # good.jpg đã xong
        bad_again = self.items[:1]
        stats = bench_ocr.run_benchmark(bad_again, self.FakeOCR(), None, out, ["pdf_page"],
                                       retry_errors=True)
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0]["status"], "error")  # chạy lại vẫn lỗi, bản ghi sau


class EvaluateTests(unittest.TestCase):
    def test_no_gt_accuracy_null_with_reason(self):
        metrics = bench_ocr.evaluate(
            [{"key": "a", "status": "ok", "rows": 1, "seconds": 1.0}],
            {"a": [{"content": "X"}]}, None)
        acc = metrics["accuracy"]
        self.assertFalse(acc["available"])
        self.assertIn("ground truth", acc["reason"])
        self.assertNotIn("cer_diacritic_sensitive", acc)  # không bịa 0

    def test_perfect_prediction_scores_zero_error(self):
        per_image = [{"key": "a.jpg", "status": "ok", "rows": 1, "seconds": 1.0}]
        raw = {"a.jpg": [{"content": "CONG TY ACONS",
                          "provenance": {"stage": "ocr", "bbox": [0, 0, 100, 20]}}]}
        gt = {"a.jpg": {"id": "A", "path": "a.jpg", "transcription": "CÔNG TY ACONS",
                        "lines": [{"text": "CÔNG TY ACONS", "box": [0, 0, 100, 20]}],
                        "protected_terms": ["ACONS"]}}
        acc = bench_ocr.evaluate(per_image, raw, gt)["accuracy"]
        self.assertTrue(acc["available"])
        self.assertGreater(acc["cer_diacritic_sensitive"], 0)      # khác dấu
        self.assertEqual(acc["cer_diacritic_insensitive"], 0.0)     # bỏ dấu thì khớp
        self.assertEqual(acc["exact_match_rate"], 0.0)              # khác hoa/thường => không exact
        self.assertEqual(acc["protected_term_recall"], 1.0)
        self.assertEqual(acc["detection"]["precision"], 1.0)
        self.assertEqual(acc["detection"]["recall"], 1.0)

    def test_gt_without_result_counted_not_scored(self):
        metrics = bench_ocr.evaluate([], {}, {"missing.jpg": {"id": "A", "path": "missing.jpg",
                                                              "transcription": "X"}})
        self.assertEqual(metrics["counts"]["gt_without_result"], 1)
        self.assertEqual(metrics["counts"]["gt_annotated"], 0)
        self.assertFalse(metrics["accuracy"]["available"])

    def test_failure_and_empty_rates(self):
        per_image = [
            {"key": "a", "status": "error", "rows": 0, "seconds": 5.0},
            {"key": "b", "status": "ok", "rows": 0, "seconds": 1.0},
            {"key": "c", "status": "ok", "rows": 2, "seconds": 3.0},
        ]
        metrics = bench_ocr.evaluate(per_image, {}, None)
        self.assertEqual(metrics["counts"]["failed"], 1)
        self.assertEqual(metrics["counts"]["succeeded"], 2)
        self.assertEqual(metrics["rates"]["failure_rate"], 0.3333)
        self.assertEqual(metrics["rates"]["empty_output_rate"], 0.5)
        # latency chỉ tính mục thành công
        self.assertEqual(metrics["latency_seconds"]["n"], 2)

    def test_occluded_boxes_excluded_from_detection(self):
        per_image = [{"key": "a", "status": "ok", "rows": 1, "seconds": 1.0}]
        raw = {"a": [{"content": "X", "provenance": {"stage": "ocr", "bbox": [0, 0, 40, 40]}}]}
        gt = {"a": {"id": "A", "path": "a", "transcription": "X",
                    "lines": [
                        {"text": "X", "box": [0, 0, 40, 40]},                       # trong vùng che -> loại
                        {"text": "Y", "box": [50, 0, 90, 40]},                      # dự đoán miss -> fn
                    ],
                    "occluded": [{"polygon": [[0, 0], [45, 0], [45, 45], [0, 45]]}]}}
        acc = bench_ocr.evaluate(per_image, raw, gt)["accuracy"]
        det = acc["detection"]
        self.assertEqual(det["false_negatives"], 1)  # chỉ tính box Y
        self.assertEqual(det["false_positives"], 1)  # box dự đoán không khớp box nào
        self.assertEqual(det["precision"], 0.0)
        self.assertEqual(det["recall"], 0.0)

    def test_rows_text_and_predicted_boxes(self):
        rows = [{"content": "a"}, {"content": 5}, {"content": "b", "provenance": {"stage": "emf_text"}},
                {"content": "c", "provenance": {"stage": "ocr", "bbox": [1, 2, 3, 4]}}]
        self.assertEqual(bench_ocr.rows_text(rows), "a\nb\nc")
        self.assertEqual(bench_ocr.predicted_boxes(rows), [[1.0, 2.0, 3.0, 4.0]])


class ConfigTests(unittest.TestCase):
    def test_gui_default_preset_matches_source_defaults(self):
        args = bench_ocr.build_parser().parse_args(["run", "somewhere"])
        cfg = bench_ocr.resolve_config(args)
        self.assertEqual(cfg["preset"], "gui-default")
        self.assertEqual(cfg["device"], "cpu")           # GUI mặc định CPU
        self.assertEqual(cfg["min_confidence"], 0.85)    # pipeline.py:799
        self.assertTrue(cfg["regions"] and cfg["ensemble"] and cfg["no_marks"] and cfg["hybrid"])
        self.assertFalse(cfg["llm"])

    def test_flag_overrides_preset(self):
        args = bench_ocr.build_parser().parse_args(
            ["run", "x", "--preset", "llm-diacritic", "--no-llm", "--device", "gpu",
             "--no-regions", "--no-ensemble", "--marks"])
        cfg = bench_ocr.resolve_config(args)
        self.assertFalse(cfg["llm"])
        self.assertFalse(cfg["regions"])
        self.assertFalse(cfg["ensemble"])
        self.assertFalse(cfg["no_marks"])
        self.assertEqual(cfg["device"], "gpu")

    def test_paddle_only_has_no_tesseract(self):
        args = bench_ocr.build_parser().parse_args(["run", "x", "--preset", "paddle-only"])
        cfg = bench_ocr.resolve_config(args)
        self.assertEqual(cfg["tesseract"], "none")

    def test_env_flags_all_four_exist(self):
        self.assertEqual(len(bench_ocr.ENV_FLAGS), 4)
        for flag in bench_ocr.ENV_FLAGS:
            self.assertTrue(flag.startswith("SILVER_"))


class ResourceMeasurementTests(unittest.TestCase):
    def test_nvidia_smi_helper_never_raises(self):
        value = bench_ocr.nvidia_smi_process_mb()
        self.assertTrue(value is None or isinstance(value, float))

    def test_gpu_memory_stats_shape(self):
        stats = bench_ocr.gpu_memory_stats()
        self.assertTrue(stats is None or isinstance(stats, dict))
        if stats:
            for key in ("allocated_mb", "max_allocated_mb", "reserved_mb", "max_reserved_mb"):
                self.assertIn(key, stats)
            self.assertIn("source", stats)

    def test_rss_helpers_return_number_or_none(self):
        for value in (bench_ocr.current_rss_mb(), bench_ocr.peak_rss_mb()):
            self.assertTrue(value is None or isinstance(value, float))

    def test_observed_max_rss_from_samples(self):
        per_image = [
            {"key": "a", "status": "ok", "rows": 1, "seconds": 1.0, "rss_mb": 100.5},
            {"key": "b", "status": "ok", "rows": 1, "seconds": 1.0, "rss_mb": 250.5},
            {"key": "c", "status": "error", "rows": 0, "rss_mb": None},
        ]
        memory = bench_ocr.evaluate(per_image, {}, None)["memory"]
        self.assertEqual(memory["observed_max_rss_mb"], 250.5)
        self.assertEqual(memory["rss_samples"], 2)
        self.assertIn("MẪU", memory["memory_note"])  # phân biệt mẫu vs đỉnh


class LatencyColdWarmTests(unittest.TestCase):
    def test_warm_latency_excludes_cold_items(self):
        per_image = [
            {"key": "a", "status": "ok", "rows": 1, "seconds": 30.0, "cold": True},
            {"key": "b", "status": "ok", "rows": 1, "seconds": 2.0, "cold": False},
            {"key": "c", "status": "ok", "rows": 1, "seconds": 4.0, "cold": False},
            {"key": "d", "status": "error", "rows": 0, "seconds": 9.0, "cold": False},
        ]
        metrics = bench_ocr.evaluate(per_image, {}, None)
        self.assertEqual(metrics["latency_seconds"]["n"], 3)
        self.assertEqual(metrics["latency_seconds"]["mean"], 12.0)
        self.assertEqual(metrics["latency_warm_seconds"]["n"], 2)
        self.assertEqual(metrics["latency_warm_seconds"]["mean"], 3.0)


class DegradationRecordingTests(unittest.TestCase):
    class FakeOCR:
        def image(self, path):
            if path.name == "empty.jpg":
                return []
            return [{"content": "X", "provenance": {"stage": "ocr", "model": "fake",
                                                    "confidence": 0.9, "bbox": [0, 0, 5, 5],
                                                    "coordinate_space": "image_pixels"}}]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        (self.root / "ok.jpg").write_bytes(b"x")
        (self.root / "empty.jpg").write_bytes(b"x")

    def test_empty_output_and_provenance_recorded(self):
        out = self.root / "out"
        out.mkdir()
        items = [bench_ocr.Item(key="ok.jpg", path=self.root / "ok.jpg", kind="image"),
                 bench_ocr.Item(key="empty.jpg", path=self.root / "empty.jpg", kind="image")]
        stats = bench_ocr.run_benchmark(items, self.FakeOCR(), None, out, ["pdf_page"])
        by_key = {s["key"]: s for s in stats}
        self.assertEqual(by_key["empty.jpg"]["degradations"], ["empty_output"])
        self.assertEqual(by_key["ok.jpg"]["degradations"], [])
        # cold chỉ là mục đầu tiên xử lý trong lần chạy tiến trình này
        self.assertTrue(by_key["ok.jpg"]["cold"])
        self.assertFalse(by_key["empty.jpg"]["cold"])
        # T6: provenance nguyên vẹn qua jsonl (phục vụ so sánh V1 vs V2 sau này)
        raw = [json.loads(line) for line in
               (out / "raw_ocr.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(raw[0]["row"]["provenance"],
                         {"stage": "ocr", "model": "fake", "confidence": 0.9,
                          "bbox": [0, 0, 5, 5], "coordinate_space": "image_pixels"})
        self.assertEqual(raw[0]["key"], "ok.jpg")


class SelectAndScaffoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        for i in range(40):
            (self.root / f"img-{i:03d}.jpg").write_bytes(b"x")

    def test_select_is_deterministic_and_even(self):
        out = self.root / "manifest.json"
        args = argparse.Namespace(source=str(self.root), count=20, out=out)
        self.assertEqual(bench_ocr.cmd_select(args), 0)
        manifest = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(manifest["corpus_size"], 40)
        self.assertEqual(manifest["selected"], 20)
        self.assertEqual(len(manifest["entries"]), 20)
        keys = [e["key"] for e in manifest["entries"]]
        self.assertEqual(keys, sorted(keys))
        # chạy lại phải ra đúng bộ key như cũ
        out2 = self.root / "manifest2.json"
        bench_ocr.cmd_select(argparse.Namespace(source=str(self.root), count=20, out=out2))
        self.assertEqual(keys, [e["key"] for e in json.loads(out2.read_text(encoding="utf-8"))["entries"]])
        keys_file = self.root / "manifest.keys.json"
        self.assertTrue(keys_file.is_file())
        self.assertEqual(json.loads(keys_file.read_text(encoding="utf-8"))["keys"], keys)

    def test_select_fewer_items_than_count(self):
        small = self.root / "small"
        small.mkdir()
        (small / "a.jpg").write_bytes(b"x")
        out = self.root / "m.json"
        bench_ocr.cmd_select(argparse.Namespace(source=str(small), count=20, out=out))
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["selected"], 1)

    def test_scaffold_from_run_artifacts(self):
        run = self.root / "run"
        run.mkdir()
        (run / "per_image.jsonl").write_text(json.dumps(
            {"key": "a.jpg", "status": "ok", "rows": 2}) + "\n" + json.dumps(
            {"key": "b.jpg", "status": "error", "rows": 0}) + "\n", encoding="utf-8")
        (run / "raw_ocr.jsonl").write_text(json.dumps(
            {"key": "a.jpg", "row": {"content": "DONG 1"}}) + "\n" + json.dumps(
            {"key": "a.jpg", "row": {"content": "DONG 2"}}) + "\n", encoding="utf-8")
        out = self.root / "gt_draft.jsonl"
        rc = bench_ocr.cmd_scaffold(argparse.Namespace(run=str(run), out=str(out), limit=0))
        self.assertEqual(rc, 0)
        records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 1)  # chỉ mục ok có rows
        self.assertEqual(records[0]["transcription"], "")
        self.assertEqual(records[0]["ocr_draft"], ["DONG 1", "DONG 2"])
        self.assertEqual(records[0]["path"], "a.jpg")
        # bản nháp chưa gán nhãn phải bị validator chặn (đúng thiết kế)
        issues = bench_ocr.validate_record(records[0], 1)
        self.assertTrue(any("transcription" in i for i in issues))


class CmdRunKeysFileTests(unittest.TestCase):
    """cmd_run end-to-end với build_engine thay thế: lọc theo --keys-file + artifact."""

    class FakeOCR:
        def image(self, path):
            return [{"content": f"NOI DUNG {path.name}",
                     "provenance": {"stage": "ocr", "model": "fake", "confidence": 0.9,
                                    "bbox": [0, 0, 5, 5]}}]

    def test_keys_file_selection_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a.jpg", "b.jpg", "c.jpg"):
                (root / name).write_bytes(b"x")
            keys_file = root / "keys.json"
            keys_file.write_text(json.dumps({"keys": ["b.jpg", "c.jpg"]}), encoding="utf-8")
            out_dir = root / "run"
            original = bench_ocr.build_engine
            bench_ocr.build_engine = lambda cfg, log=print: (self.FakeOCR(), None, {"fake": True})
            try:
                args = bench_ocr.build_parser().parse_args(
                    ["run", str(root), "--keys-file", str(keys_file), "--out", str(out_dir),
                     "--preset", "tiles-only", "--tesseract", "none"])
                self.assertEqual(bench_ocr.cmd_run(args), 0)
            finally:
                bench_ocr.build_engine = original
            per_image = bench_ocr.load_per_image(out_dir / "per_image.jsonl")
            self.assertEqual([r["key"] for r in per_image], ["b.jpg", "c.jpg"])
            run_config = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(run_config["selection"]["matched"], 2)
            self.assertEqual(run_config["selection"]["of"], 3)
            self.assertIn("engine_init", run_config)
            self.assertIn("engine_warnings", run_config)
            env = json.loads((out_dir / "environment.json").read_text(encoding="utf-8"))
            # environment.json ghi sau build_engine: env_flags phản ánh trạng thái tiến trình tại thời điểm đó
            self.assertEqual(env["env_flags"], {flag: os.environ.get(flag) for flag in bench_ocr.ENV_FLAGS})
            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["counts"]["items"], 2)
            self.assertIn("engine_init", metrics)


class TextPresenceMetricTests(unittest.TestCase):
    """T4: metric có-không-chữ chỉ tính nhãn do người xác minh trong GT."""

    def _run(self, gt):
        per_image = [
            {"key": "has.jpg", "status": "ok", "rows": 3, "seconds": 1.0},    # OCR ra dòng
            {"key": "none.jpg", "status": "ok", "rows": 0, "seconds": 1.0},   # OCR rỗng
            {"key": "unk.jpg", "status": "ok", "rows": 2, "seconds": 1.0},    # chưa gán nhãn
        ]
        raw = {"has.jpg": [{"content": "X"}], "unk.jpg": [{"content": "Y"}]}
        return bench_ocr.evaluate(per_image, raw, gt)["accuracy"]["text_presence"]

    def test_confusion_only_from_verified_labels(self):
        p = self._run({
            "has.jpg": {"id": "A", "path": "has.jpg", "transcription": "X",
                        "text_presence": "has_text"},
            "none.jpg": {"id": "B", "path": "none.jpg", "transcription": "",
                         "text_presence": "no_text"},
            "unk.jpg": {"id": "C", "path": "unk.jpg", "transcription": "Y"},
        })
        self.assertEqual(p["true_positives"], 1)
        self.assertEqual(p["true_negatives"], 1)
        self.assertEqual(p["false_positives"], 0)
        self.assertEqual(p["false_negatives"], 0)
        self.assertEqual(p["unverified_items"], 1)   # unk.jpg không được tính
        self.assertEqual(p["verified_items"], 2)
        self.assertEqual(p["precision"], 1.0)
        self.assertEqual(p["recall"], 1.0)
        self.assertEqual(p["f1"], 1.0)
        self.assertEqual(p["false_positive_rate_on_no_text"], 0.0)
        self.assertEqual(p["empty_output_rate_on_has_text"], 0.0)

    def test_empty_output_on_has_text_is_fn(self):
        p = self._run({
            "has.jpg": {"id": "A", "path": "has.jpg", "transcription": "X",
                        "text_presence": "has_text"},    # OCR ra dòng -> TP
            "none.jpg": {"id": "B", "path": "none.jpg", "transcription": "",
                         "text_presence": "has_text"},   # người xác minh: CÓ chữ, OCR rỗng -> FN
        })
        self.assertEqual(p["false_negatives"], 1)
        self.assertEqual(p["true_positives"], 1)
        self.assertEqual(p["recall"], 0.5)
        self.assertEqual(p["empty_output_rate_on_has_text"], 0.5)
        self.assertEqual(p["precision"], 1.0)

    def test_hallucinated_text_on_no_text_is_fp(self):
        raw = {"none.jpg": [{"content": "BỊ ẢO"}]}
        per_image = [{"key": "none.jpg", "status": "ok", "rows": 1, "seconds": 1.0}]
        p = bench_ocr.evaluate(per_image, raw, {
            "none.jpg": {"id": "B", "path": "none.jpg", "transcription": "",
                         "text_presence": "no_text"},
        })["accuracy"]["text_presence"]
        self.assertEqual(p["false_positives"], 1)
        self.assertEqual(p["true_negatives"], 0)
        self.assertEqual(p["false_positive_rate_on_no_text"], 1.0)

    def test_no_gt_no_presence_block(self):
        metrics = bench_ocr.evaluate([{"key": "a", "status": "ok", "rows": 1, "seconds": 1.0}],
                                     {"a": [{"content": "X"}]}, None)
        self.assertNotIn("text_presence", metrics["accuracy"])

    def test_gt_label_without_run_result_counted_separately(self):
        p = self._run({
            "missing.jpg": {"id": "Z", "path": "missing.jpg", "transcription": "",
                            "text_presence": "no_text"},
            "none.jpg": {"id": "B", "path": "none.jpg", "transcription": "",
                         "text_presence": "no_text"},
        })
        self.assertEqual(p["no_result_items"], 1)   # missing.jpg không có trong per_image
        self.assertEqual(p["true_negatives"], 1)


class CategoryTests(unittest.TestCase):
    """T1: phân loại mục cho báo cáo latency theo loại rời nhau."""

    def test_item_category_pdf_page(self):
        rec = {"kind": "pdf_page", "key": "a.pdf#1", "path": "a.pdf"}
        self.assertEqual(bench_ocr.item_category(rec, []), "pdf_ocr")

    def test_item_category_native_from_provenance(self):
        rec = {"kind": "image", "key": "a.emf", "path": "a.emf"}
        rows = [{"content": "x", "provenance": {"stage": "emf_text"}}]
        self.assertEqual(bench_ocr.item_category(rec, rows), "native_text")

    def test_item_category_raster_from_ocr_rows(self):
        rec = {"kind": "image", "key": "a.jpg", "path": "a.jpg"}
        rows = [{"content": "x", "provenance": {"stage": "ocr"}}]
        self.assertEqual(bench_ocr.item_category(rec, rows), "raster_ocr")

    def test_item_category_empty_output_uses_extension_heuristic(self):
        rec = {"kind": "image", "key": "a.emf", "path": "dir/A.emf"}
        self.assertEqual(bench_ocr.item_category(rec, []), "native_text")   # suy luận theo đuôi
        rec2 = {"kind": "image", "key": "b.jpg", "path": "dir/B.JPG"}
        self.assertEqual(bench_ocr.item_category(rec2, []), "raster_ocr")

    def test_evaluate_reports_category_counts_and_latency(self):
        per_image = [
            {"key": "a.jpg", "kind": "image", "path": "a.jpg", "status": "ok", "rows": 1,
             "seconds": 2.0},
            {"key": "b.pdf#1", "kind": "pdf_page", "path": "b.pdf", "status": "ok", "rows": 1,
             "seconds": 4.0},
            {"key": "c.emf", "kind": "image", "path": "c.emf", "status": "ok", "rows": 1,
             "seconds": 8.0},
        ]
        raw = {"a.jpg": [{"content": "x", "provenance": {"stage": "ocr"}}],
               "b.pdf#1": [{"content": "y", "provenance": {"stage": "ocr"}}],
               "c.emf": [{"content": "z", "provenance": {"stage": "emf_text"}}]}
        metrics = bench_ocr.evaluate(per_image, raw, None)
        self.assertEqual(metrics["counts"]["by_category"],
                         {"raster_ocr": 1, "native_text": 1, "pdf_ocr": 1})
        by_cat = metrics["latency_by_category"]
        self.assertEqual(by_cat["raster_ocr"]["mean"], 2.0)
        self.assertEqual(by_cat["native_text"]["mean"], 8.0)
        self.assertEqual(by_cat["pdf_ocr"]["mean"], 4.0)
        self.assertEqual(by_cat["overall"]["n"], 3)
        self.assertIn("suy luận", metrics["category_note"])


class TextPresenceValidatorTests(unittest.TestCase):
    def test_valid_no_text_with_empty_transcription(self):
        issues = bench_ocr.validate_record(
            {"id": "A", "path": "a.jpg", "transcription": "", "text_presence": "no_text"}, 1)
        self.assertEqual(issues, [])

    def test_invalid_presence_value(self):
        issues = bench_ocr.validate_record(
            {"id": "A", "path": "a.jpg", "transcription": "X", "text_presence": "maybe"}, 1)
        self.assertTrue(any("text_presence" in i for i in issues))

    def test_no_text_with_nonempty_transcription_is_contradiction(self):
        issues = bench_ocr.validate_record(
            {"id": "A", "path": "a.jpg", "transcription": "CÓ CHỮ", "text_presence": "no_text"}, 1)
        self.assertTrue(any("mâu thuẫn" in i for i in issues))

    def test_empty_transcription_without_presence_flag_still_flagged(self):
        issues = bench_ocr.validate_record(
            {"id": "A", "path": "a.jpg", "transcription": ""}, 1)
        self.assertTrue(any("no_text" in i for i in issues))


class ScaffoldEmptyOutputTests(unittest.TestCase):
    """T5: scaffold đưa mục empty-output lên đầu, priority rõ ràng."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        run = self.root / "run"
        run.mkdir()
        (run / "per_image.jsonl").write_text("\n".join([
            json.dumps({"key": "z-filled.jpg", "path": "z-filled.jpg", "status": "ok", "rows": 1}),
            json.dumps({"key": "a-empty.jpg", "path": "a-empty.jpg", "status": "ok", "rows": 0}),
            json.dumps({"key": "err.jpg", "path": "err.jpg", "status": "error", "rows": 0}),
        ]), encoding="utf-8")
        self.run = run

    def test_empty_items_first_with_priority(self):
        out = self.root / "gt.jsonl"
        rc = bench_ocr.cmd_scaffold(argparse.Namespace(run=str(self.run), out=str(out), limit=0))
        self.assertEqual(rc, 0)
        records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["path"] for r in records], ["a-empty.jpg", "z-filled.jpg"])
        self.assertEqual(records[0]["priority"], "empty_output")
        self.assertIsNone(records[1]["priority"])
        self.assertIn("text_presence", records[0]["notes"])
        # lỗi vẫn bị loại khỏi scaffold
        self.assertNotIn("err.jpg", [r["path"] for r in records])


class InvestigateTests(unittest.TestCase):
    def test_empty_output_analysis_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            (run / "per_image.jsonl").write_text("\n".join([
                json.dumps({"key": "empty.jpg", "path": str(root / "empty.jpg"), "status": "ok",
                            "rows": 0, "seconds": 3.0, "warnings": [], "degradations": ["empty_output"]}),
                json.dumps({"key": "full.jpg", "path": str(root / "full.jpg"), "status": "ok",
                            "rows": 5, "seconds": 2.0}),
            ]), encoding="utf-8")
            img = root / "empty.jpg"
            from PIL import Image
            Image.new("RGB", (32, 24), "white").save(img)
            write_json = json.dumps
            (run / "run_config.json").write_text(write_json({
                "config": {"device": "cpu", "preset": "gui-default"},
                "selection": {"keys_file": str(root / "manifest.keys.json")},
                "effective_features": {}, "engine_init": {"seconds": 18.4},
            }), encoding="utf-8")
            (root / "manifest.keys.json").write_text(json.dumps({"keys": ["empty.jpg"]}),
                                                     encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps(
                {"entries": [{"key": "empty.jpg", "path": "empty.jpg", "sha256": "abc"}]}),
                encoding="utf-8")
            out = run / "analysis.json"
            rc = bench_ocr.cmd_investigate(argparse.Namespace(run=str(run), out=str(out)))
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["empty_output_items"], 1)
            self.assertEqual(data["total_items"], 2)
            item = data["items"][0]
            self.assertEqual(item["key"], "empty.jpg")
            self.assertEqual(item["format"], "JPEG")
            self.assertEqual(item["width"], 32)
            self.assertEqual(item["bytes"], img.stat().st_size)
            self.assertTrue(item["human_annotation_required"])
            self.assertEqual(item["manifest_entry"]["sha256"], "abc")
            self.assertIn("lọc", item["evidence_note"])

    def test_investigate_no_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            self.assertEqual(bench_ocr.cmd_investigate(argparse.Namespace(run=str(run), out=None)), 2)


class ResumeGuardTests(unittest.TestCase):
    """T6: resume phải dừng khi cấu hình/dataset khác artifact cũ."""

    class FakeOCR:
        def image(self, path):
            return [{"content": f"NOI DUNG {path.name}",
                     "provenance": {"stage": "ocr", "model": "fake", "confidence": 0.9,
                                    "bbox": [0, 0, 5, 5]}}]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        for name in ("a.jpg", "b.jpg"):
            (self.root / name).write_bytes(b"x")
        self.keys_file = self.root / "keys.json"
        self.keys_file.write_text(json.dumps({"keys": ["a.jpg", "b.jpg"]}), encoding="utf-8")
        self.out_dir = self.root / "run"
        self.original = bench_ocr.build_engine
        bench_ocr.build_engine = lambda cfg, log=print: (self.FakeOCR(), None, {"fake": True})
        self.addCleanup(lambda: setattr(bench_ocr, "build_engine", self.original))

    def _run(self, *extra):
        args = bench_ocr.build_parser().parse_args(
            ["run", str(self.root), "--keys-file", str(self.keys_file), "--out", str(self.out_dir),
             "--preset", "tiles-only", "--tesseract", "none", *extra])
        return bench_ocr.cmd_run(args)

    def test_first_run_ok_then_same_config_resume_ok(self):
        self.assertEqual(self._run(), 0)
        self.assertEqual(self._run(), 0)   # cùng cấu hình + dataset -> resume hợp lệ

    def test_different_device_blocks_resume(self):
        self.assertEqual(self._run(), 0)
        self.assertEqual(self._run("--device", "gpu"), 3)
        # --resume-force cho qua có chủ đích
        self.assertEqual(self._run("--device", "gpu", "--resume-force"), 0)

    def test_different_keys_file_blocks_resume(self):
        self.assertEqual(self._run(), 0)
        other = self.root / "other-keys.json"
        other.write_text(json.dumps({"keys": ["a.jpg"]}), encoding="utf-8")
        args = bench_ocr.build_parser().parse_args(
            ["run", str(self.root), "--keys-file", str(other), "--out", str(self.out_dir),
             "--preset", "tiles-only", "--tesseract", "none"])
        self.assertEqual(bench_ocr.cmd_run(args), 3)

    def test_keys_file_sha_recorded_in_run_config(self):
        self.assertEqual(self._run(), 0)
        cfg = json.loads((self.out_dir / "run_config.json").read_text(encoding="utf-8"))
        expected = bench_ocr.sha256_file(self.keys_file)
        self.assertEqual(cfg["selection"]["keys_file_sha256"], expected)

    def test_environment_captures_checkpoints_and_git(self):
        self.assertEqual(self._run(), 0)
        env = json.loads((self.out_dir / "environment.json").read_text(encoding="utf-8"))
        self.assertIn("git_head", env)
        self.assertIn("git_status", env)
        self.assertIn("model_checkpoints", env)
        if env["model_checkpoints"]["paddle"]:
            self.assertEqual(env["model_checkpoints"]["paddle"]["detector"], "PP-OCRv5_server_det")


if __name__ == "__main__":
    unittest.main()