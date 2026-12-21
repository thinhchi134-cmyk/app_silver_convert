"""Detector adapter interface — Phase 03 (Task 3).

NGUYÊN TẮC:
- Adapter MỎNG: chỉ biết "ảnh numpy → polygon + score theo không gian ảnh đầu
  vào". KHÔNG biết plan/tile/cache/budget — những thứ đó thuộc detect stage.
  EngineDetections/Candidate do stage ghép danh tính, adapter trả DetectorRawResult.
- Input duy nhất: numpy uint8 RGB (H, W, 3). KHÔNG nhận PIL — paddlex SILENTLY
  ignore PIL (probe 1: "Not supported input data type ... has been ignored") ⇒
  nhận PIL là mất dữ liệu âm thầm, adapter refuse tường minh.
- Lazy init MỘT lần cho session; capabilities() trả lời được KHÔNG cần init
  (kiểm tra cấu hình/hệ thống nhẹ).
- Lỗi CÓ CẤU TRÚC (DetectorError + code) — stage đếm sự kiện, không để exception
  thoát khỏi pipeline (spec Phase 03 §12); adapter không swallow lỗi thành rỗng.
- KHÔNG tạo adapter rỗng cho model chưa triển khai (CRAFT/DBNet++ xem DECISION_LOG
  — feasibility report, không phải placeholder code).
- Registry chỉ nhận adapter có `name` duy nhất và capabilities khai báo trung thực.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from core.aero.regions.detection import DetectorCapabilities, DetectorConfig, DetectorIdentity


# ---------------------------------------------------------------------------
# Errors có cấu trúc (Task 3) — stage bắt được và ghi event, không crash
# ---------------------------------------------------------------------------

class DetectorError(Exception):
    """Lỗi detector có cấu trúc. `code` xác định để benchmark/log phân loại."""

    def __init__(self, code: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail or {}

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "detail": self.detail}


class DetectorInitError(DetectorError):
    """Init/model load thất bại (thiếu checkpoint, import paddle lỗi, OOM lúc init...)."""


class DetectorInferenceError(DetectorError):
    """Inference thất bại trên input hợp lệ (engine lỗi, OOM khi predict...)."""


class UnsupportedInputError(DetectorError):
    """Input vi phạm contract adapter (dtype/shape/loại không hỗ trợ)."""


# ---------------------------------------------------------------------------
# I/O contract của adapter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectorInput:
    """Một ảnh đưa vào inference. `key` là danh tính caller (vd: tile_id) —
    adapter giữ nguyên để đối chiếu kết quả, không diễn giải."""

    key: str
    array: np.ndarray          # uint8, shape (h, w, 3), C-contiguous không bắt buộc

    def __post_init__(self):
        arr = self.array
        if not isinstance(arr, np.ndarray):
            raise UnsupportedInputError(
                "unsupported_input",
                f"adapter chỉ nhận numpy.ndarray, nhận {type(arr).__name__}",
                {"key": self.key})
        if arr.dtype != np.uint8:
            raise UnsupportedInputError(
                "unsupported_input", f"dtype phải uint8, nhận {arr.dtype}",
                {"key": self.key})
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise UnsupportedInputError(
                "unsupported_input",
                f"shape phải (h, w, 3), nhận {arr.shape}", {"key": self.key})


@dataclass(frozen=True)
class DetectorRawResult:
    """Kết quả thô MỘT input — polygon theo không gian ảnh đầu vào (input-image).
    Score None nếu engine không public — KHÔNG bịa số."""

    key: str
    polygons: tuple            # tuple các polygon; mỗi polygon tuple ((x, y), ...) float
    scores: tuple              # cùng thứ tự; float | None
    input_size: tuple          # (w, h) kích thước ảnh ĐÃ đưa vào (adapter không resize)
    seconds: float
    warnings: tuple = ()


# ---------------------------------------------------------------------------
# Adapter ABC + registry
# ---------------------------------------------------------------------------

class BaseDetectorAdapter(ABC):
    """Interface adapter detection. Implementations phải:
    - idempotent init/close; initialize() gọi nhiều lần không load lại model;
    - run_batch (impl của detect_batch) trả kết quả ĐÚNG THỨ TỰ và ĐỦ số lượng
      (lỗi từng input ⇒ raise DetectorInferenceError, không trả thiếu quietly);
      base class kiểm tra init + non-empty trước khi delegate;
    - không mutate array đầu vào.
    """

    name: str = ""             # override trong subclass; registry kiểm tra không rỗng

    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        self._identity: DetectorIdentity | None = None

    # --- capabilities & identity ------------------------------------------
    @abstractmethod
    def capabilities(self) -> DetectorCapabilities:
        """Khai báo năng lực THỰC TẾ (đã probe) — không cần init model."""

    @property
    def identity(self) -> DetectorIdentity:
        if self._identity is None:
            raise DetectorInitError("not_initialized",
                                    f"adapter '{self.name}' chưa initialize()")
        return self._identity

    @property
    def is_initialized(self) -> bool:
        return self._identity is not None

    @abstractmethod
    def initialize(self) -> DetectorIdentity:
        """Load model (lazy, MỘT lần). Idempotent. Lỗi ⇒ DetectorInitError."""

    # --- inference ----------------------------------------------------------
    def detect_batch(self, inputs) -> list:
        """Inference một batch — base class kiểm tra init TRƯỚC khi delegate.
        Trả list[DetectorRawResult] cùng thứ tự inputs; lỗi ⇒ DetectorInferenceError."""
        inputs = list(inputs)
        if self._identity is None:
            raise DetectorInitError("not_initialized",
                                    f"adapter '{self.name}' chưa initialize()")
        if not inputs:
            return []
        return self.run_batch(inputs)

    @abstractmethod
    def run_batch(self, inputs: list) -> list:
        """Impl inference thật của adapter (đã qua kiểm tra init + non-empty)."""

    def detect(self, single: DetectorInput) -> DetectorRawResult:
        """Tiện nghi batch=1 — validate contract dùng chung."""
        results = self.detect_batch([single])
        if len(results) != 1:
            raise DetectorInferenceError(
                "batch_size_mismatch",
                f"detect trả {len(results)} kết quả cho 1 input", {"key": single.key})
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


def register_detector(cls: type) -> type:
    if not (isinstance(cls, type) and issubclass(cls, BaseDetectorAdapter)):
        raise TypeError(f"{cls!r} không kế thừa BaseDetectorAdapter")
    name = getattr(cls, "name", "")
    if not name or not isinstance(name, str):
        raise ValueError(f"adapter cần thuộc tính 'name' không rỗng: {cls!r}")
    if name in _ADAPTER_REGISTRY and _ADAPTER_REGISTRY[name] is not cls:
        raise ValueError(f"trùng tên adapter '{name}'")
    _ADAPTER_REGISTRY[name] = cls
    return cls


def create_detector(name: str, config: DetectorConfig | None = None) -> BaseDetectorAdapter:
    if name == 'paddle_ppocr_det' and name not in _ADAPTER_REGISTRY:
        from core.aero.regions import det_paddle_ppocr  # lazy registration; no model import
        _ADAPTER_REGISTRY[name] = det_paddle_ppocr.PaddlePPDetAdapter
    if name == 'vlm_ground_det' and name not in _ADAPTER_REGISTRY:
        from core.aero.regions import det_vlm_ground  # lazy registration; no model import
        _ADAPTER_REGISTRY[name] = det_vlm_ground.VlmGroundDetAdapter
    cls = _ADAPTER_REGISTRY.get(name)
    if cls is None:
        raise DetectorInitError(
            "unknown_detector", f"adapter không đăng ký: '{name}'",
            {"available": sorted(_ADAPTER_REGISTRY)})
    return cls(config)


def available_detectors() -> tuple:
    return tuple(sorted(_ADAPTER_REGISTRY))
