"""Loader + chuẩn hóa ảnh cho Image Intelligence (Task 1/2, Phase 01).

Nguyên tắc:
- KHÔNG import module legacy (core.ocr.*, ocr_router, ...); tham chiếu đường
  load legacy duy nhất là để đối chiếu hành vi (ocr_router.py:329-365):
  EMF trả về bởi extraction native riêng, PIL open + exif_transpose,
  DecompressionBomb -> fallback. Ở đây EMF/WMF là NOT_APPLICABLE (không import
  legacy để xử lý) và bomb limit của PIL KHÔNG bị tắt — vượt 2x limit là FAILED.
- Ảnh chuẩn hóa chỉ tồn tại trong bộ nhớ của một lần chạy; không ghi pixel ra
  đĩa (Amendment 7: persist_content=False mặc định).
- Ảnh lỗi/không hỗ trợ -> FAILED tường minh kèm event, không im lặng bỏ qua.
- Multi-frame (TIFF): ghi warning + event, chỉ dùng frame 0, không bỏ frame im lặng.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from core.aero.types import (
    AeroConfig,
    AeroEvent,
    EventLevel,
    ImageEvidence,
    ImageInput,
    ProcessingState,
)

# Định dạng vector: extraction native thuộc phạm vi legacy (core/ocr/emf_text.py),
# KHÔNG nằm trong raster profiling của Phase 01.
VECTOR_EXTENSIONS = {".emf", ".wmf", ".svg"}

# Mode chuẩn hóa hợp lệ sau chuyển đổi; mode khác -> convert("RGB") + warning.
_PASSTHROUGH_MODES = {"RGB"}
_ALPHA_MODES = {"RGBA", "LA"}


@dataclass(frozen=True)
class LoadOutcome:
    """Kết quả load: state + metadata + (nếu đọc được) ảnh chuẩn hóa trong bộ nhớ."""

    state: ProcessingState
    input: ImageInput | None = None
    evidence: ImageEvidence | None = None
    image: Image.Image | None = None      # đã chuẩn hóa (EXIF + mode), chỉ trong bộ nhớ
    events: tuple[AeroEvent, ...] = ()


def _event(stage: str, level: EventLevel, code: str, message: str, detail=None) -> AeroEvent:
    return AeroEvent(stage=stage, level=level, code=code, message=message, detail=detail)


def _transparency_stats(rgba: Image.Image) -> dict:
    alpha = np.asarray(rgba.split()[-1])
    return {
        "alpha_min": int(alpha.min()),
        "alpha_max": int(alpha.max()),
        "transparent_fraction": round(float(np.mean(alpha == 0)), 5),
        "semi_transparent_fraction": round(float(np.mean((alpha > 0) & (alpha < 255))), 5),
    }


def load_image(path: Path | str, config: AeroConfig | None = None) -> LoadOutcome:
    """Load + chuẩn hóa một file ảnh. Không bao giờ sửa file nguồn."""
    config = config or AeroConfig()
    p = Path(path)

    if not p.is_file():
        return LoadOutcome(
            state=ProcessingState.FAILED,
            events=(_event("load", EventLevel.ERROR, "file_missing",
                           f"không tồn tại hoặc không phải file: {p}"),),
        )

    ext = p.suffix.lower()
    if ext in VECTOR_EXTENSIONS:
        try:
            inp = ImageInput.of(p)
            input_dict = inp.to_dict()
        except OSError as exc:
            return LoadOutcome(
                state=ProcessingState.FAILED,
                events=(_event("load", EventLevel.ERROR, "input_unreadable", str(exc)),),
            )
        return LoadOutcome(
            state=ProcessingState.NOT_APPLICABLE,
            input=inp,
            events=(_event("load", EventLevel.INFO, "vector_format_out_of_scope",
                           f"{ext} là định dạng vector — raster profiling Phase 01 không áp dụng; "
                           "extraction native thuộc phạm vi legacy, không import trong AERO.",
                           {"input": input_dict}),),
        )

    try:
        inp = ImageInput.of(p)
    except OSError as exc:
        return LoadOutcome(
            state=ProcessingState.FAILED,
            events=(_event("load", EventLevel.ERROR, "input_unreadable", str(exc),
                           {"path": str(p)}),),
        )

    events: list[AeroEvent] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            img = Image.open(p)
        for w in caught:
            if issubclass(w.category, Image.DecompressionBombWarning):
                events.append(_event(
                    "load", EventLevel.WARNING, "decompression_bomb_warning",
                    str(w.message), {"path": str(p)}))
    except Image.DecompressionBombError as exc:
        return LoadOutcome(
            state=ProcessingState.FAILED, input=inp,
            events=(_event("load", EventLevel.ERROR, "decompression_bomb",
                           f"vượt 2x PIL MAX_IMAGE_PIXELS ({Image.MAX_IMAGE_PIXELS}); "
                           "không nâng limit để profile.", {"path": str(p), "detail": str(exc)}),),
        )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return LoadOutcome(
            state=ProcessingState.FAILED, input=inp,
            events=(_event("load", EventLevel.ERROR, "image_unreadable",
                           f"không đọc được ảnh: {type(exc).__name__}: {exc}",
                           {"path": str(p)}),),
        )

    try:
        opened = img  # giữ tham chiếu để giải phóng file handle ở cuối
        # --- multi-frame: dùng frame 0, khai báo chứ không bỏ im lặng -----------
        n_frames = int(getattr(img, "n_frames", 1))
        if n_frames > 1:
            events.append(_event(
                "load", EventLevel.WARNING, "multi_frame_image",
                f"ảnh có {n_frames} frame — Phase 01 chỉ profile frame 0.",
                {"n_frames": n_frames}))
            img.seek(0)

        source_size = (int(img.width), int(img.height))
        source_mode = img.mode
        fmt = img.format

        # --- bomb guard tự kiểm theo limit HIỆN TẠI (không bao giờ nâng limit) ---
        limit = Image.MAX_IMAGE_PIXELS
        pixels = source_size[0] * source_size[1]
        if limit and pixels > 2 * limit:
            return LoadOutcome(
                state=ProcessingState.FAILED, input=inp,
                events=(*events, _event(
                    "load", EventLevel.ERROR, "decompression_bomb",
                    f"{pixels} px vượt 2x limit {limit} — FAILED tường minh.",
                    {"pixels": pixels, "limit": limit})),
            )
        if limit and pixels > limit and not any(e.code == "decompression_bomb_warning" for e in events):
            events.append(_event(
                "load", EventLevel.WARNING, "decompression_bomb_warning",
                f"{pixels} px vượt limit {limit}.", {"pixels": pixels, "limit": limit}))

        # --- EXIF orientation (tag 274) ------------------------------------------
        try:
            orientation = int(img.getexif().get(274, 1) or 1)
        except (AttributeError, TypeError, ValueError):
            orientation = 1
            events.append(_event("load", EventLevel.WARNING, "exif_unreadable",
                                 "không đọc được EXIF — coi như orientation 1."))
        if orientation not in range(1, 9):
            events.append(_event("load", EventLevel.WARNING, "orientation_invalid",
                                 f"orientation {orientation} ngoài 1..8 — coi như 1.",
                                 {"orientation": orientation}))
            orientation = 1

        img = ImageOps.exif_transpose(img)   # áp dụng orientation -> normalized
        normalized_size = (int(img.width), int(img.height))

        # --- chuẩn hóa mode về RGB (white-composite với alpha) --------------------
        warnings_list: list[str] = [e.message for e in events if e.level is EventLevel.WARNING]
        transparency = None
        if img.mode in _ALPHA_MODES or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            transparency = _transparency_stats(rgba)
            base = Image.new("RGB", rgba.size, (255, 255, 255))
            base.paste(rgba, mask=rgba.split()[-1])
            img = base
            warnings_list.append("alpha được white-composite sang RGB; thống kê alpha giữ trong evidence.")
        elif img.mode == "CMYK":
            img = img.convert("RGB")
            warnings_list.append("CMYK được chuyển sang RGB (convert mặc định của Pillow).")
            events.append(_event("load", EventLevel.WARNING, "mode_converted",
                                 "CMYK -> RGB.", {"from": "CMYK", "to": "RGB"}))
        elif img.mode not in _PASSTHROUGH_MODES:
            previous = img.mode
            img = img.convert("RGB")
            warnings_list.append(f"mode {previous} được chuyển sang RGB.")
            events.append(_event("load", EventLevel.WARNING, "mode_converted",
                                 f"{previous} -> RGB.", {"from": previous, "to": "RGB"}))

        # --- giải phóng file handle ------------------------------------------------
        # Pillow giữ handle thật ở `_fp` (multi-frame TIFF: `fp` có thể đã None sau
        # load nhưng `_fp` còn mở); Image.close() -> _close_fp() đóng cả hai.
        # Ảnh trả về luôn là bản copy/transpose/convert độc lập nên close() an toàn.
        try:
            opened.close()
        except OSError:
            pass

        evidence = ImageEvidence(
            input=inp,
            source_size=source_size,
            normalized_size=normalized_size,
            format=fmt,
            source_mode=source_mode,
            normalized_mode=img.mode,
            n_frames=n_frames,
            exif_orientation=orientation,
            transparency=transparency,
            loader="pil",
            warnings=tuple(dict.fromkeys(warnings_list)),
        )
        return LoadOutcome(state=ProcessingState.SUCCESS, input=inp,
                           evidence=evidence, image=img, events=tuple(events))
    except (OSError, ValueError) as exc:
        try:
            opened.close()
        except OSError:
            pass
        return LoadOutcome(
            state=ProcessingState.FAILED, input=inp,
            events=(*events, _event("load", EventLevel.ERROR, "image_unreadable",
                                    f"lỗi khi chuẩn hóa: {type(exc).__name__}: {exc}",
                                    {"path": str(p)})),
        )