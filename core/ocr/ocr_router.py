"""Optional Vietnamese/English OCR with bounded crops and source coordinates."""

from dataclasses import dataclass
from io import BytesIO
import math
import re
import subprocess
import warnings
from pathlib import Path

from PIL import Image, ImageOps

from .paddle_engine import PaddleReader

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
def open_ocr(mode, minimum, device="cpu", *, tesseract_path=None, tesseract_languages="vie+eng"):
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
    return OCR(readers, minimum, pdf_reader=pdf_reader)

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
    #Lọc và ghép kết quả. chunks() loại chữ có điểm tin cậy thấp hoặc tọa độ không hợp lệ, đổi tọa độ từ vùng cắt về hệ tọa độ chung, rồi bỏ chữ trùng ở các vùng cắt chồng nhau.
    def chunks(self, width, height, crop, page=None, coordinate_space="image_pixels"):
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
                        accepted.append((text, reading.confidence, (left + x1, top + y1, left + x2, top + y2), model, original))
                    if accepted:
                        break
            for text, confidence, bbox, model, original in accepted:
                key = re.sub(r"\s+", " ", text.casefold())
                boxes = seen.setdefault(key, [])
                if any(overlaps(bbox, box) for box in boxes):
                    continue
                boxes.append(bbox)
                output.append({
                    "page_number": page, "section_title": "OCR", "content": text,
                    "provenance": {"stage": "ocr", "model": model, "confidence": confidence,
                                   **({"first_pass_text": original} if original else {}),
                                   "bbox": bbox, "coordinate_space": coordinate_space},
                })
        return output

    def image(self, source):
        try:
            with Image.open(source) as original, ImageOps.exif_transpose(original) as image:
                return self.chunks(*image.size, lambda box: image.crop(box).convert("RGB"))
        except Image.DecompressionBombError:
            import pyvips

            image = pyvips.Image.new_from_file(str(source)).autorot()

            def crop(box):
                left, top, right, bottom = box
                tile = image.crop(left, top, right-left, bottom-top)
                with Image.open(BytesIO(tile.write_to_buffer(".png"))) as decoded:
                    return decoded.convert("RGB")

            return self.chunks(image.width, image.height, crop)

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
