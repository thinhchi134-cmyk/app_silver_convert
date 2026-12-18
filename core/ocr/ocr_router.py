"""Optional Vietnamese/English OCR with bounded crops and source coordinates."""

from dataclasses import dataclass
from io import BytesIO
import math
import os
from importlib.util import find_spec
import re
import subprocess
import warnings
from core.processing.unicode_normalizer import without_accents
from pathlib import Path

from PIL import Image, ImageOps

from .paddle_engine import PaddleReader
from .region_merge import merge_regions

TILE = 2400
STRIDE = 2160
PDF_SCALE = 3

# hàm add_arguments(parser) thêm các đối số dòng lệnh liên quan đến OCR vào parser. Nó cho phép người dùng chọn chế độ OCR, đặt ngưỡng độ tin cậy tối thiểu và chọn thiết bị (CPU hoặc GPU) cho PaddleOCR.
def add_arguments(parser):
    parser.add_argument("--tesseract-path", type=Path, help="Tesseract executable for scanned PDF pages.")
    parser.add_argument("--tesseract-languages", default="vie+eng")
    parser.add_argument("--ocr", choices=("paddle", "google", "fallback", "tesseract"),
                        help="OCR images and scanned PDF pages. Google modes send crops to Cloud Vision.")
    parser.add_argument("--ocr-min-confidence", type=float, default=0.85)
    parser.add_argument("--ocr-device", choices=("cpu", "gpu"), default="cpu",
                        help="Device for local PaddleOCR. GPU requires a CUDA-enabled PaddlePaddle build.")

# hàm validate_arguments(parser, args) kiểm tra các đối số OCR đã được cung cấp. 
#Nó đảm bảo rằng giá trị độ tin cậy tối thiểu nằm trong khoảng từ 0 đến 1 và nếu chế độ OCR là GPU, thì chế độ OCR phải là "paddle" hoặc "fallback". Nếu không, nó sẽ báo lỗi.
def validate_arguments(parser, args):
    if args.tesseract_path and args.ocr not in {"paddle", "tesseract"}:
        parser.error("--tesseract-path requires --ocr paddle or tesseract")
    if not 0 <= args.ocr_min_confidence <= 1:
        parser.error("--ocr-min-confidence must be between 0 and 1")
    if args.ocr_device == "gpu" and args.ocr not in {"paddle", "fallback"}:
        parser.error("--ocr-device gpu requires --ocr paddle or --ocr fallback")

# Kết quả OCR bất biến gồm văn bản, độ tin cậy và tọa độ vùng chữ.
@dataclass(frozen=True)
class Reading:
    text: str
    confidence: float
    box: tuple[int, int, int, int]
    polygon: tuple[tuple[int, int], ...] | None = None

# Bộ đọc văn bản trên ảnh bằng PaddleOCR.


class GoogleReader:
    name = "google-vision/document-text-detection"

    def __init__(self):
        from google.cloud import vision

        self.vision = vision
        self.client = vision.ImageAnnotatorClient()

    def read(self, image):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        response = self.client.document_text_detection(
            image=self.vision.Image(content=buffer.getvalue()), retry=None, timeout=30
        )
        if response.error.message:
            raise RuntimeError(response.error.message)
        for page in response.full_text_annotation.pages:
            for block in page.blocks:
                for paragraph in block.paragraphs:
                    words = paragraph.words
                    if not words:
                        continue
                    text = " ".join("".join(symbol.text for symbol in word.symbols) for word in words)
                    vertices = paragraph.bounding_box.vertices
                    if vertices:
                        xs, ys = zip(*((v.x, v.y) for v in vertices))
                        yield Reading(text, min(word.confidence for word in words),
                                      (min(xs), min(ys), max(xs), max(ys)))

# Chọn bộ đọc và tạo đối tượng OCR với ngưỡng tin cậy đã cấu hình.
def open_ocr(mode, minimum, device="cpu", *, tesseract_path=None, tesseract_languages="vie+eng",
             ensemble=False, regions=False, no_marks=False):
    no_marks = no_marks or os.environ.get("SILVER_OCR_NO_MARKS") == "1"
    readers = []
    if mode in {"paddle", "fallback"}:
        readers.append(PaddleReader(device))
    if mode in {"google", "fallback"}:
        readers.append(GoogleReader())
    pdf_reader = None
    if tesseract_path:
        from core.ocr.tesseract_engine import TesseractReader

        pdf_reader = TesseractReader(tesseract_path, tesseract_languages)
    if mode == "tesseract" and pdf_reader:
        readers.append(pdf_reader)
        pdf_reader = None
    ocr = OCR(readers, minimum, pdf_reader=pdf_reader)
    ocr.no_marks = no_marks
    if (readers and isinstance(readers[0], PaddleReader)
            and (regions or os.environ.get("SILVER_OCR_REGIONS") == "1")):
        ocr.regions = True
    auto_ensemble = (readers and isinstance(readers[0], PaddleReader)
                     and os.environ.get("SILVER_OCR_ENSEMBLE") == "1")
    if readers and (ensemble or auto_ensemble):
        from .ensemble import ensemble_readers
        from .tesseract_engine import find_tesseract

        try:
            ocr.ensemble_readers = ensemble_readers(device, tesseract_path or find_tesseract())
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            warnings.warn(f"Bỏ qua ensemble OCR: {error}", RuntimeWarning)
    if readers and os.environ.get("SILVER_HYBRID_OCR") == "1":
        from .hybrid_review import HybridReview
        from .tesseract_engine import TesseractReader, find_tesseract

        executable = tesseract_path or find_tesseract()
        try:
            if not executable:
                raise ValueError("chưa có Tesseract")
            if not find_spec("vietocr") or not find_spec("torch"):
                raise ValueError("Python xử lý chưa cài VietOCR hoặc PyTorch")
            ocr.hybrid = HybridReview(TesseractReader(executable, "eng"),
                                      os.environ.get("SILVER_VIETOCR_WEIGHTS"))
            print("OCR ảnh tự động đọc lại tiếng Việt bằng VietOCR CPU và tiếng Anh bằng Tesseract", flush=True)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            warnings.warn(f"Bỏ qua VietOCR/Tesseract đọc lại: {error}", RuntimeWarning)
    # Phase 11 — seam tích hợp AERO DUY NHẤT (MASTER_SPEC §7): opt-in qua env,
    # bundled runtime không bao giờ V2 (B9). Adapter nhận legacy object qua
    # injection — core/aero không import core.ocr (isolation).
    if (os.environ.get("SILVER_AERO_ENABLED") == "1"
            and os.environ.get("SILVER_BUNDLED_RUNTIME") != "1"):
        from core.aero.compat import build_compat_ocr

        ocr = build_compat_ocr(ocr, minimum=minimum, no_marks=no_marks,
                               accents_fn=without_accents)
    return ocr

# tạo ra các ô (tiles) từ hình ảnh dựa trên chiều rộng, chiều cao, kích thước ô và bước nhảy.
def tiles(width, height):
    for top in range(0, max(1, height - TILE + STRIDE), STRIDE):
        for left in range(0, max(1, width - TILE + STRIDE), STRIDE):
            yield left, top, min(left + TILE, width), min(top + TILE, height)

# tránh các ô chồng lấn quá mức dựa trên diện tích chồng lấn so với diện tích nhỏ hơn của hai ô.
def overlaps(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    overlap = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    return overlap > 0.5 * min((x2 - x1) * (y2 - y1), (a2 - a1) * (b2 - b1))
#lớp điều phối việc đọc chữ và chuyển kết quả thành chunks của Silver.
# đầu tiên là nhận ảnh hoặc trang PDF qua image() hoặc pdf_page(), rồi chia thành các vùng nhỏ để đọc.
# sau đó gọi bộ đọc theo cấu hình. Ở chế độ fallback, mỗi vùng được thử bằng PaddleOCR trước. Nếu vùng đó không có kết quả đạt bộ lọc, nó thử Google Vision.
class OCR:
    def __init__(self, readers, minimum, *, pdf_reader=None):
        self.readers = readers
        self.minimum = minimum
        self.pdf_reader = pdf_reader
        self.hybrid = None
        self.ensemble_readers = None
        self.regions = False
        self.no_marks = False

    def _export_rows(self, rows):
        if not self.no_marks:
            return rows
        for row in rows:
            row["content_no_marks"] = without_accents(row["content"])
        return rows

    def _finish_image(self, image, rows):
        if self.ensemble_readers:
            try:
                from .ensemble import review_ensemble
                rows = review_ensemble(image, rows, self.ensemble_readers, enhance=self.regions)
            except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as error:
                warnings.warn(f"Ensemble OCR skipped: {error}", RuntimeWarning)
                self.ensemble_readers = None
        if self.hybrid:
            try:
                rows = self.hybrid.review(image, rows)
            except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                warnings.warn(f"Hybrid OCR skipped: {error}", RuntimeWarning)
                self.hybrid = None
        return self._export_rows(merge_regions(rows, ignore_marks=self.no_marks))

    def _region_pass(self, image):
        """Pipeline vùng: tự tìm khối chữ, tăng họa từng khối rồi đọc trọn vẹn."""
        from .enhance_region import enhance
        from .regions import detect_blocks

        reader = self.readers[0]
        # Full-resolution tiles recover small or isolated text missed by the region scan.
        rows = self.chunks(*image.size, lambda box: image.crop(box).convert("RGB"))
        try:
            blocks = detect_blocks(image, reader)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            warnings.warn(f"Region detection: {error}", RuntimeWarning)
            return rows
        if not blocks:
            return rows
        seen = {}
        for region, line_boxes in blocks:
            left, top, right, bottom = region
            crop = image.crop(region)
            local = [(x - left, y - top, x2 - left, y2 - top) for x, y, x2, y2 in line_boxes]
            # Khối nhiều dòng đọc ở cỡ nguyên bản: phóng to khối làm detection gộp
            # các dòng sát nhau thành một (đo trên biển hiệu IMG_3602, 17/12/2026).
            # Khối một dòng thì phóng to an toàn vì không có dòng nào bên cạnh để gộp;
            # việc tăng họa từng dòng diễn ra ở bước ensemble đọc lại.
            if len(local) == 1:
                big, scale = enhance(crop, local)
            else:
                big, scale = crop.convert("RGB"), 1.0
            try:
                readings = list(reader.read(big))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                warnings.warn(f"Region OCR: {error}", RuntimeWarning)
                continue
            for reading in readings:
                text = reading.text.strip()
                if (not math.isfinite(reading.confidence) or reading.confidence < self.minimum
                        or not any(char.isalnum() for char in text)):
                    continue
                x1, y1, x2, y2 = reading.box
                if not (0 <= x1 < x2 <= big.width and 0 <= y1 < y2 <= big.height):
                    continue
                bbox = (left + int(x1 / scale), top + int(y1 / scale),
                        left + int(x2 / scale), top + int(y2 / scale))
                key = re.sub(r"\s+", " ", text.casefold())
                boxes = seen.setdefault(key, [])
                if any(overlaps(bbox, box) for box in boxes):
                    continue
                boxes.append(bbox)
                rows.append({
                    "page_number": None, "section_title": "OCR", "content": text,
                    "provenance": {"stage": "ocr", "model": reader.name, "confidence": reading.confidence,
                                   "bbox": bbox, "coordinate_space": "image_pixels", "region_scale": scale,
                                   **({"text_polygon": [(left + round(x / scale), top + round(y / scale))
                                                        for x, y in reading.polygon]} if reading.polygon else {})},
                })
        return merge_regions(rows, ignore_marks=self.no_marks)
    #Lọc và ghép kết quả. chunks() loại chữ có điểm tin cậy thấp hoặc tọa độ không hợp lệ, đổi tọa độ từ vùng cắt về hệ tọa độ chung, rồi bỏ chữ trùng ở các vùng cắt chồng nhau.
    def chunks(self, width, height, crop, page=None, coordinate_space="image_pixels", rejected=None):
        seen = {}
        output = []
        for left, top, right, bottom in tiles(width, height):
            with crop((left, top, right, bottom)) as tile:
                readers = [self.pdf_reader, *self.readers] if page is not None and self.pdf_reader else self.readers
                accepted = []
                for reader in readers:
                    accepted = []
                    try:
                        readings = list(reader.read(tile))
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        if reader is not self.pdf_reader:
                            raise
                        warnings.warn(f"Tesseract lỗi ở trang {page}, thử PaddleOCR: {error}", RuntimeWarning)
                        continue
                    replacements = {}
                    if rejected is not None and tile.size == (width, height) and isinstance(reader, PaddleReader):
                        from .vietnamese_retry import PRICE
                        rejected.extend(r for r in readings if .6 <= r.confidence < self.minimum and PRICE.match(r.text))
                    retries = {}
                    if page is None and isinstance(reader, PaddleReader) and max(tile.size) <= 480:
                        from .retry_small import recover
                        strong = [r for r in readings if r.confidence >= self.minimum and r.text.strip()]
                        try:
                            for result, anchor in recover(tile, reader, self.minimum, strong):
                                retries[len(readings)] = anchor
                                readings.append(result)
                        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
                            warnings.warn(f"Small image OCR: {error}", RuntimeWarning)
                    if page is None and (isinstance(reader, PaddleReader) and self.pdf_reader
                                         or reader.name.startswith("tesseract/")):
                        reviewer = self.pdf_reader or reader
                        from .line_review import review_lines, suspicious, vertical_lines
                        valid = [r for r in readings if r.confidence >= getattr(reader, "minimum", self.minimum)
                                 and any(c.isalnum() for c in r.text)]
                        if max(tile.size) <= 1200 and (not valid or any(suspicious(r.text) for r in readings)):
                            try:
                                for extra in list(vertical_lines(tile, reviewer, valid)):
                                    replacements[len(readings)] = (extra, "vie")
                                    readings.append(extra)
                            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                                warnings.warn(f"Vertical OCR: {error}", RuntimeWarning)
                        replacements.update(review_lines(tile, readings, reviewer))
                    for index, reading in enumerate(readings):
                        model = reader.name
                        original = None
                        minimum = getattr(reader, "minimum", self.minimum)
                        info = {}
                        if index in retries:
                            anchor = retries[index]
                            info = {"ocr_retry": "rotation_consensus", "anchor_text": anchor.text,
                                    "anchor_confidence": anchor.confidence}
                            minimum = min(minimum, reading.confidence)
                        if index in replacements:
                            original = reading.text if reading is not replacements[index][0] else None
                            reading, language = replacements[index]
                            model = f"tesseract/{language}"
                            minimum = reviewer.minimum
                        text = reading.text.strip()
                        if (not math.isfinite(reading.confidence) or reading.confidence < minimum
                                or not any(char.isalnum() for char in text)):
                            continue
                        x1, y1, x2, y2 = reading.box
                        if not (0 <= x1 < x2 <= tile.width and 0 <= y1 < y2 <= tile.height):
                            continue
                        if reading.polygon:
                            info["text_polygon"] = [(left + x, top + y) for x, y in reading.polygon]
                        accepted.append((text, reading.confidence, (left + x1, top + y1, left + x2, top + y2), model, original, info))
                    if accepted and page is None and isinstance(reader, PaddleReader) and not left and not top:
                        from .drawing import enhance
                        try:
                            accepted = enhance(tile, reader, accepted, self.minimum, self.pdf_reader)
                        except (ImportError, ValueError, RuntimeError, OSError, AttributeError, subprocess.SubprocessError) as error:
                            warnings.warn(f"Drawing OCR: {error}", RuntimeWarning)
                    if accepted:
                        break
            for text, confidence, bbox, model, original, info in accepted:
                key = re.sub(r"\s+", " ", text.casefold())
                boxes = seen.setdefault(key, [])
                if any(overlaps(bbox, box) for box in boxes):
                    continue
                boxes.append(bbox)
                output.append({
                    "page_number": page, "section_title": "OCR", "content": text,
                    "provenance": {"stage": "ocr", "model": model, "confidence": confidence,
                                   **info, **({"first_pass_text": original} if original else {}),
                                   "bbox": bbox, "coordinate_space": coordinate_space},
                })
        return merge_regions(output)

    def image(self, source):
        if str(source).lower().endswith(".emf"):
            from .emf_text import native_lines
            native = native_lines(source)
            if native:
                return self._export_rows(native)
        try:
            with Image.open(source) as original, ImageOps.exif_transpose(original) as image:
                rejected = []
                if self.regions:
                    rows = self._region_pass(image)
                else:
                    rows = self.chunks(*image.size, lambda box: image.crop(box).convert("RGB"), rejected=rejected)
                if self.pdf_reader and self.minimum <= .85:
                    from .vietnamese_retry import review
                    try:
                        rows = review(image, rows, self.pdf_reader, rejected)
                        if self.readers and isinstance(self.readers[0], PaddleReader):
                            from .content_review import review_content
                            from .word_review import reading_order, review_words
                            rows = review_content(image, rows, self.readers[0], self.pdf_reader)
                            return reading_order(self._finish_image(image, review_words(image, rows, self.pdf_reader)))
                    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
                        warnings.warn(f"Vietnamese OCR: {error}", RuntimeWarning)
                return self._finish_image(image, rows)
        except Image.DecompressionBombError:
            import pyvips

            image = pyvips.Image.new_from_file(str(source)).autorot()

            def crop(box):
                left, top, right, bottom = box
                tile = image.crop(left, top, right-left, bottom-top)
                with Image.open(BytesIO(tile.write_to_buffer(".png"))) as decoded:
                    return decoded.convert("RGB")

            return self._export_rows(self.chunks(image.width, image.height, crop))

    def pdf_page(self, page):
        import pymupdf

        def crop(box):
            clip = pymupdf.Rect(*(value / PDF_SCALE for value in box)) & page.rect
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(PDF_SCALE, PDF_SCALE),
                                     clip=clip, colorspace=pymupdf.csRGB, alpha=False)
            return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)

        return self.chunks(math.ceil(page.rect.width * PDF_SCALE),
                           math.ceil(page.rect.height * PDF_SCALE), crop,
                           page=page.number + 1, coordinate_space="pdf_pixels_216dpi")

    def pdf_image_retry(self, page):
        import pymupdf
        scale = min(2, 2600 / max(page.rect.width, page.rect.height))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale,scale), colorspace=pymupdf.csRGB)
        image = Image.frombytes("RGB", (pix.width,pix.height), pix.samples)
        rows = self.chunks(*image.size, lambda box: image.crop(box))
        if self.pdf_reader and self.readers and isinstance(self.readers[0], PaddleReader):
            from .vietnamese_retry import review
            from .content_review import review_content
            from .word_review import reading_order, review_words
            rows = review(image, rows, self.pdf_reader, [])
            rows = review_content(image, rows, self.readers[0], self.pdf_reader)
            rows = reading_order(merge_regions(review_words(image, rows, self.pdf_reader)))
        for row in rows:
            meta = row["provenance"]
            meta.update(bbox=tuple(round(v*PDF_SCALE/scale) for v in meta["bbox"]),
                        coordinate_space="pdf_pixels_216dpi", pdf_render_scale=scale)
            if meta.get("text_polygon"):
                meta["text_polygon"] = [(round(x*PDF_SCALE/scale), round(y*PDF_SCALE/scale))
                                        for x, y in meta["text_polygon"]]
        return rows
