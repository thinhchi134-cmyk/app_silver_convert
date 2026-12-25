"""Lazy page rendering with an on-disk thumbnail cache.

Pages are rendered one at a time and released immediately; nothing keeps a
full-document bitmap set in RAM (spec section 21).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image


def _pixmap_to_image(pixmap) -> Image.Image:
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples,
                          "raw", "RGB")


def render_page(doc, page_number: int, dpi: int) -> Image.Image:
    """Render one page (1-based) at the given DPI and return an RGB image."""
    import pymupdf
    page = doc.load_page(page_number - 1)
    zoom = dpi / 72.0
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return _pixmap_to_image(pixmap)


def render_clip(doc, page_number: int, bbox, dpi: int, padding: float = 6.0) -> Image.Image:
    """Render a region (PDF points) of one page; used for evidence crops."""
    import pymupdf
    page = doc.load_page(page_number - 1)
    rect = pymupdf.Rect(bbox) & page.rect
    if rect.is_empty or rect.width < 4 or rect.height < 4:
        rect = pymupdf.Rect(page.rect)
    else:
        rect = rect + (-padding, -padding, padding, padding)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72.0, dpi / 72.0), clip=rect,
                          alpha=False)
    return _pixmap_to_image(pix)


class ThumbnailCache:
    """Disk cache for low-DPI page thumbnails, keyed by content hash + page."""

    def __init__(self, directory: Path, file_sha: str, dpi: int):
        self.directory = Path(directory)
        self.prefix = f"{file_sha[:16]}-{dpi}"
        self.dpi = dpi

    def _path(self, page_number: int) -> Path:
        return self.directory / f"{self.prefix}-p{page_number}.jpg"

    def get(self, doc, page_number: int) -> Image.Image:
        path = self._path(page_number)
        if path.is_file():
            try:
                with Image.open(path) as stored:
                    return stored.convert("RGB")
            except OSError:
                path.unlink(missing_ok=True)
        image = render_page(doc, page_number, self.dpi)
        self.directory.mkdir(parents=True, exist_ok=True)
        image.save(path, "JPEG", quality=82)
        return image


def encode_jpeg(image: Image.Image, max_side: int, quality: int = 88) -> bytes:
    import base64
    import io
    preview = image.copy()
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, "JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()