"""Rec adapter interface — Phase 07 (gương detectors.py, spec Phase 07 §7).

NGUYÊN TẮC:
- Adapter MỎNG: chỉ biết "ảnh numpy (một dòng chữ) → text + confidence".
  KHÔNG biết region/variant/cache/budget/policy — những thứ đó thuộc rec stage.
- Input duy nhất: numpy uint8 RGB (H, W, 3). PaddleOCR/paddlex SILENTLY ignore
  PIL (probe Phase 03 + Phase 07: "Not supported input data type ... ignored")
  ⇒ adapter refuse input không phải ndarray NGAY từ contract RecInput.
- Lazy init MỘT lần cho session; available() trả lời KHÔNG cần init model
  (kiểm tra cấu hình/hệ thống nhẹ).
- Lỗi CÓ CẤU TRÚC (RecAdapterError + code) — stage đếm sự kiện, không để
  exception thoát pipeline; adapter không swallow lỗi thành text rỗng.
- Text trả về là RAW text của engine — adapter KHÔNG strip/normalize/sửa
  (raw preservation; việc chuẩn hóa là Phase 08).
- Registry chỉ nhận adapter đã triển khai thật (rules 6.4 — không stub rỗng).
  VietOCR (candidate, chờ quyết định P4/P5) nằm NGOÀI core/aero vì isolation
  cấm import `vietocr` trong aero — plug-in ở tools/, inject qua stage.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from core.aero.recognizers.recognition import RecModelCard


# ---------------------------------------------------------------------------
# Errors có cấu trúc — stage bắt được và ghi event, không crash
# ---------------------------------------------------------------------------

class RecAdapterError(Exception):
    """Lỗi rec adapter có cấu trúc. `code` phân loại để benchmark/log."""

    def __init__(self, code: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail or {}

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "detail": self.detail}


class RecInitError(RecAdapterError):
    """Init/load model thất bại (thiếu checkpoint, import lỗi, thiếu binary...)."""


class RecInferenceError(RecAdapterError):
    """Inference thất bại trên input hợp lệ (engine lỗi, OOM...)."""


class UnsupportedRecInputError(RecAdapterError):
    """Input vi phạm contract adapter (dtype/shape/loại không hỗ trợ)."""


# ---------------------------------------------------------------------------
# I/O contract của adapter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RecInput:
    """Một ảnh dòng chữ đưa vào inference. `key` là danh tính caller (vd:
    variant_id) — adapter giữ nguyên để đối chiếu kết quả, không diễn giải."""

    key: str
    array: np.ndarray          # uint8, shape (h, w, 3)

    def __post_init__(self):
        arr = self.array
        if not isinstance(arr, np.ndarray):
            raise UnsupportedRecInputError(
                "unsupported_input",
                f"adapter chỉ nhận numpy.ndarray, nhận {type(arr).__name__}",
                {"key": self.key})
        if arr.dtype != np.uint8:
            raise UnsupportedRecInputError(
                "unsupported_input", f"dtype phải uint8, nhận {arr.dtype}",
                {"key": self.key})
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise UnsupportedRecInputError(
                "unsupported_input",
                f"shape phải (h, w, 3), nhận {arr.shape}", {"key": self.key})


@dataclass(frozen=True)
class RecRawResult:
    """Kết quả thô MỘT input. confidence None nếu engine không public — KHÔNG
    bịa số. text là raw text (có thể rỗng khi engine không đọc ra gì)."""

    key: str
    text: str
    confidence: float | None
    input_size: tuple          # (w, h) ảnh ĐÃ đưa vào (adapter không resize)
    seconds: float
    warnings: tuple = ()


# ---------------------------------------------------------------------------
# Adapter ABC + registry
# ---------------------------------------------------------------------------

class BaseRecAdapter(ABC):
    """Interface adapter recognition. Implementations phải:
    - idempotent init/close; initialize() gọi nhiều lần không load lại model;
    - recognize_batch (impl của recognize) trả kết quả ĐÚNG THỨ TỰ và ĐỦ số
      lượng (lỗi từng input ⇒ raise RecInferenceError, không trả thiếu quietly);
    - không mutate array đầu vào; không sửa/normalize text engine trả về.
    """

    name: str = ""             # override trong subclass; registry kiểm tra không rỗng

    def __init__(self, config=None):
        self.config = config
        self._card: RecModelCard | None = None

    # --- capabilities & identity ------------------------------------------
    @abstractmethod
    def available(self) -> dict:
        """KHÔNG init model: engine có khả dụng trên máy này không
        ({"available": bool, "reason": str|None}) — kiểm tra nhẹ."""

    @property
    def card(self) -> RecModelCard:
        if self._card is None:
            raise RecInitError("not_initialized",
                               f"adapter '{self.name}' chưa initialize()")
        return self._card

    @property
    def is_initialized(self) -> bool:
        return self._card is not None

    @abstractmethod
    def initialize(self) -> RecModelCard:
        """Load model (lazy, MỘT lần). Idempotent. Lỗi ⇒ RecInitError."""

    # --- inference ----------------------------------------------------------
    def recognize_batch(self, inputs) -> list:
        """Base class kiểm tra init TRƯỚC khi delegate. Trả list[RecRawResult]
        cùng thứ tự inputs; lỗi ⇒ RecInferenceError."""
        inputs = list(inputs)
        if self._card is None:
            raise RecInitError("not_initialized",
                               f"adapter '{self.name}' chưa initialize()")
        if not inputs:
            return []
        return self.run_batch(inputs)

    @abstractmethod
    def run_batch(self, inputs: list) -> list:
        """Impl inference thật (đã qua kiểm tra init + non-empty)."""

    def recognize(self, single: RecInput) -> RecRawResult:
        results = self.recognize_batch([single])
        if len(results) != 1:
            raise RecInferenceError(
                "batch_size_mismatch",
                f"recognize trả {len(results)} kết quả cho 1 input", {"key": single.key})
        return results[0]

    # --- lifecycle -----------------------------------------------------------
    @abstractmethod
    def close(self) -> None:
        """Giải phóng model/tài nguyên. Idempotent."""

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


# ---------------------------------------------------------------------------
# Registry — chỉ nhận adapter đã triển khai thật (không placeholder)
# ---------------------------------------------------------------------------

_ADAPTER_REGISTRY: dict[str, type] = {}


def register_recognizer(cls: type) -> type:
    if not (isinstance(cls, type) and issubclass(cls, BaseRecAdapter)):
        raise TypeError(f"{cls!r} không kế thừa BaseRecAdapter")
    name = getattr(cls, "name", "")
    if not name or not isinstance(name, str):
        raise ValueError(f"adapter cần thuộc tính 'name' không rỗng: {cls!r}")
    if name in _ADAPTER_REGISTRY and _ADAPTER_REGISTRY[name] is not cls:
        raise ValueError(f"trùng tên adapter '{name}'")
    _ADAPTER_REGISTRY[name] = cls
    return cls


def create_recognizer(name: str, config=None) -> BaseRecAdapter:
    if name == "paddle_rec" and name not in _ADAPTER_REGISTRY:
        from core.aero.recognizers import rec_paddle  # lazy registration; no model import
        _ADAPTER_REGISTRY[name] = rec_paddle.PaddleRecAdapter
    if name == "tesseract_rec" and name not in _ADAPTER_REGISTRY:
        from core.aero.recognizers import rec_tesseract  # lazy registration
        _ADAPTER_REGISTRY[name] = rec_tesseract.TesseractRecAdapter
    cls = _ADAPTER_REGISTRY.get(name)
    if cls is None:
        raise RecInitError(
            "unknown_recognizer", f"adapter không đăng ký: '{name}'",
            {"available": sorted(_ADAPTER_REGISTRY),
             "hint": "vietocr là plug-in ngoài core/aero (isolation) — import "
                     "tools.aero_rec_vietocr trước khi dùng --engines vietocr"})
    return cls(config)


def available_recognizers() -> tuple:
    return tuple(sorted(_ADAPTER_REGISTRY))