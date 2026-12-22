"""Unit test cost_preflight — Smart Priority Queue (spec §3).

Preflight không OCR/render: chỉ metadata + sample tối đa 5 trang PDF, chỉ liệt
kê member archive, chỉ đọc kích thước ảnh. Không bao giờ raise.
"""
import io
import tarfile
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
from PIL import Image

from core.processing.cost_preflight import (
    DEFAULT_P5_SIZE_BYTES, FileEstimate, PreflightConfig, _sample_indices,
    aggregate, estimate_path, scan_priority,
)


def make_pdf(path, pages, text_pages=frozenset()):
    doc = pymupdf.open()
    for index in range(pages):
        page = doc.new_page()
        if index in text_pages:
            page.insert_text((72, 72), f"Trang {index + 1}")
    doc.save(str(path))
    doc.close()
    return path


class ScanPriorityTests(unittest.TestCase):
    def test_default_brackets(self):
        self.assertEqual(scan_priority(1), "P1")
        self.assertEqual(scan_priority(10), "P1")
        self.assertEqual(scan_priority(11), "P2")
        self.assertEqual(scan_priority(50), "P2")
        self.assertEqual(scan_priority(51), "P3")
        self.assertEqual(scan_priority(100), "P3")
        self.assertEqual(scan_priority(101), "P4")

    def test_custom_brackets(self):
        brackets = (5, 20, 50)
        self.assertEqual(scan_priority(5, brackets), "P1")
        self.assertEqual(scan_priority(6, brackets), "P2")
        self.assertEqual(scan_priority(51, brackets), "P4")


class SampleIndicesTests(unittest.TestCase):
    def test_spread_and_bounds(self):
        indices = _sample_indices(100, 5)
        self.assertEqual(len(indices), 5)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 99)
        self.assertEqual(indices, sorted(set(indices)))

    def test_short_document(self):
        self.assertEqual(_sample_indices(3, 5), [0, 1, 2])
        self.assertEqual(_sample_indices(1, 5), [0])


class TextAndImageTests(unittest.TestCase):
    def test_txt_is_p0(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ghi-chu.txt"
            path.write_text("nội dung", encoding="utf-8")
            est = estimate_path(path)
            self.assertEqual(est.priority, "P0")
            self.assertIsNone(est.estimated_ocr_pages)

    def test_office_is_p0(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bang.xlsx"
            path.write_bytes(b"PK\x03\x04")
            self.assertEqual(estimate_path(path).priority, "P0")

    def test_image_is_p1(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "anh.png"
            Image.new("RGB", (64, 48)).save(path)
            est = estimate_path(path)
            self.assertEqual(est.priority, "P1")
            self.assertEqual(est.estimated_ocr_pages, 1)

    def test_unknown_extension_defaults_p2(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "la.pdf.bak"
            path.write_bytes(b"x")
            self.assertEqual(estimate_path(path).priority, "P2")

    def test_size_over_p5_threshold_escalates(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "lon.txt"
            path.write_text("x", encoding="utf-8")
            est = estimate_path(path, size_bytes=DEFAULT_P5_SIZE_BYTES + 1)
            self.assertEqual(est.priority, "P5")
            self.assertTrue(any("ngưỡng tài nguyên" in reason for reason in est.reasons))


class PdfTests(unittest.TestCase):
    def test_text_pdf_is_p0_with_ocr_estimate(self):
        with TemporaryDirectory() as tmp:
            path = make_pdf(Path(tmp) / "text.pdf", 10, text_pages={0, 2, 7, 9})
            est = estimate_path(path)
            self.assertEqual(est.priority, "P0")
            self.assertEqual(est.page_count, 10)
            self.assertEqual(est.estimated_ocr_pages, 2)  # round(10 * (1 - 0.8))

    def test_scan_pdf_uses_brackets(self):
        with TemporaryDirectory() as tmp:
            small = make_pdf(Path(tmp) / "scan5.pdf", 5)
            self.assertEqual(estimate_path(small).priority, "P1")
            mid = make_pdf(Path(tmp) / "scan30.pdf", 30)
            self.assertEqual(estimate_path(mid).priority, "P2")

    def test_big_scan_is_p4_with_ocr_estimate(self):
        with TemporaryDirectory() as tmp:
            path = make_pdf(Path(tmp) / "scan120.pdf", 120)
            est = estimate_path(path)
            self.assertEqual(est.priority, "P4")
            self.assertEqual(est.page_count, 120)
            self.assertEqual(est.estimated_ocr_pages, 120)

    def test_p5_escalation_by_ocr_pages(self):
        with TemporaryDirectory() as tmp:
            path = make_pdf(Path(tmp) / "scan120.pdf", 120)
            config = PreflightConfig(p5_ocr_pages=100)
            self.assertEqual(estimate_path(path, config).priority, "P5")

    def test_encrypted_pdf_is_p4(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = make_pdf(tmp / "src.pdf", 2)
            enc = tmp / "enc.pdf"
            doc = pymupdf.open(str(src))
            doc.save(str(enc), user_pw="secret", encryption=pymupdf.PDF_ENCRYPT_AES_256)
            doc.close()
            est = estimate_path(enc)
            self.assertEqual(est.priority, "P4")
            self.assertTrue(any("mã hóa" in reason for reason in est.reasons))

    def test_corrupt_pdf_does_not_raise(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hoi.pdf"
            path.write_bytes(b"%PDF-1.4\n" + bytes(range(256)) * 4)
            est = estimate_path(path)
            self.assertEqual(est.priority, "P4")
            self.assertTrue(any("preflight lỗi" in reason for reason in est.reasons))

    def test_missing_pdf_does_not_raise(self):
        with TemporaryDirectory() as tmp:
            est = estimate_path(Path(tmp) / "khong-ton-tai.pdf")
            self.assertEqual(est.priority, "P4")


class ArchiveTests(unittest.TestCase):
    def test_zip_listing_counts_nested_without_recursing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gom.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("a.txt", "nội dung")
                archive.writestr("inner/inner.zip", "PK\x03\x04")
                archive.writestr("bin/big.bin", "x" * 1024)
            est = estimate_path(path)
            self.assertEqual(est.page_count, 3)
            self.assertEqual(est.priority, "P2")  # member nặng nhất: loại mặc định
            self.assertTrue(any("nested" in reason for reason in est.reasons))

    def test_tar_gz_members(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gom.tar.gz"
            with tarfile.open(path, "w:gz") as archive:
                for name in ("a.txt", "b.txt"):
                    data = name.encode("utf-8")
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
            est = estimate_path(path)
            self.assertEqual(est.page_count, 2)
            self.assertEqual(est.priority, "P0")

    def test_corrupt_zip_is_p4(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hong.zip"
            path.write_bytes(b"PK\x03\x04" + bytes(range(256)))
            est = estimate_path(path)
            self.assertEqual(est.priority, "P4")
            self.assertTrue(any("liệt kê" in reason for reason in est.reasons))


class AggregateTests(unittest.TestCase):
    def test_worst_cost_ocr(self):
        estimates = [FileEstimate("P0", 1.0, None, 2), FileEstimate("P3", 2.0, None, 30),
                     FileEstimate("P1", 0.5, None, None)]
        worst, cost, ocr = aggregate(estimates)
        self.assertEqual((worst, round(cost, 6), ocr), ("P3", 3.5, 32))


class RobustnessTests(unittest.TestCase):
    def test_directory_path_does_not_raise(self):
        with TemporaryDirectory() as tmp:
            est = estimate_path(Path(tmp))
            self.assertEqual(est.priority, "P2")


if __name__ == "__main__":
    unittest.main()