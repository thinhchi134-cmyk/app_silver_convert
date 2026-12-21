"""PaddleOCR rec-only adapter — Phase 07 (baseline MANDATORY, spec §6).

Bọc `paddleocr.TextRecognition` — PUBLIC API top-level export (probe Phase 07,
18/12/2026, checkpoint đã cache trong ~/.paddlex):
- `TextRecognition(model_name=, model_dir=, device=)` — recognition-only predictor,
  KHÔNG init detection.
- predict NHẬN list[ndarray uint8 HxWx3] (probe batch=2 → 2 results) và
  `str` path; **PIL bị paddlex SILENTLY IGNORE** ("Not supported input data
  type ... has been ignored", probe) ⇒ adapter refuse input không phải ndarray
  NGAY từ contract RecInput, và validate số result == số input sau predict.
- Result `TextRecResult` keys = [input_path, page_index, input_img, rec_text,
  rec_score, vis_font] — rec_text (str) + rec_score (float) là output public;
  KHÔNG có raw probability ⇒ confidence chỉ là engine confidence chưa
  calibration (cấm so sánh cross-engine raw — spec Phase 07 §1).
- Checkpoint cache: latin_PP-OCRv5_mobile_rec + PP-OCRv5_server_rec đã có
  (~/.paddlex/official_models); KHÔNG tự download — pre-check thư mục trước
  khi init (gương det_paddle_ppocr).
- Default model của TextRecognition = PP-OCRv6_medium_rec (CHƯA cache) ⇒ config
  bắt buộc model_name trong checkpoint đã cache.
- torch-phải-preload-paddle workaround (libiomp5md.dll) — tiền lệ
  paddle_engine.py:15-21 / det_paddle_ppocr.py; adapter làm cùng, ghi rõ.
- KHÔNG đụng `core/ocr/paddle_engine.py` (legacy PaddleReader giữ nguyên —
  isolation + spec §7 wrap/reference, không modify).

Charset (không fabricate): latin_PP-OCRv5_mobile_rec là họ latin — tiếng Việt
có dấu CHƯA được verify trong repo (legacy comment paddle_engine.py:6: mobile
giữ dấu, server giữ skeleton — ensemble complement nhau). Ghi vào model card
notes; verdict lịch sử còn mở (AUDIT §10.2).
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass

import numpy as np

from core.aero.regions.detection import sha256_json
from core.aero.regions.det_paddle_ppocr import _cache_root, checkpoint_digest
from core.aero.recognizers.rec_adapters import (
    BaseRecAdapter,
    RecAdapterError,
    RecInferenceError,
    RecInitError,
    RecInput,
    RecRawResult,
    register_recognizer,
)
from core.aero.recognizers.recognition import RecModelCard

SCORE_SEMANTICS = ("rec_score — engine confidence của text nhận dạng, CHƯA "
                   "calibration; cấm so sánh trực tiếp với engine khác")


@dataclass(frozen=True)
class PaddleRecConfig:
    """Cấu hình tường minh adapter paddle rec — mọi trường ảnh hưởng kết quả
    đều nằm trong config_hash (cache key)."""

    model_name: str = "latin_PP-OCRv5_mobile_rec"   # checkpoint đã cache (probe)
    model_dir: str | None = None                    # None = cache chuẩn paddlex
    device: str = "auto"                            # "auto" | "gpu:N" | "cpu"

    def config_hash(self) -> str:
        return sha256_json(self.to_dict())[:32]

    def to_dict(self) -> dict:
        return {"model_name": self.model_name, "model_dir": self.model_dir,
                "device": self.device}


_TEXT_RECOGNITION = None           # lazy: class TextRecognition sau initialize()
_IMPORT_LOCK_FAILED = False        # ghi nhớ import fail để không retry im lặng


def _import_text_recognition():
    """Import paddleocr.TextRecognition với torch-preload workaround
    (libiomp5md.dll — tiền lệ paddle_engine.py:15-21). Import MỘT lần."""
    global _TEXT_RECOGNITION, _IMPORT_LOCK_FAILED
    if _TEXT_RECOGNITION is not None:
        return _TEXT_RECOGNITION
    if _IMPORT_LOCK_FAILED:
        raise RecInitError("paddle_import_failed",
                           "lỗi import paddleocr trước đó trong process này")
    try:
        import torch  # noqa: F401 — preload workaround (D6 precedent)
        from paddleocr import TextRecognition
    except Exception as exc:  # noqa: BLE001 — mọi lỗi import đều có cấu trúc
        _IMPORT_LOCK_FAILED = True
        raise RecInitError(
            "paddle_import_failed",
            f"không import được paddleocr: {type(exc).__name__}: {exc}") from exc
    _TEXT_RECOGNITION = TextRecognition
    return _TEXT_RECOGNITION


@register_recognizer
class PaddleRecAdapter(BaseRecAdapter):
    """Adapter PP-OCRv5 recognition-only (paddleocr.TextRecognition)."""

    name = "paddle_rec"

    def __init__(self, config: PaddleRecConfig | None = None):
        super().__init__(config or PaddleRecConfig())
        self._model = None
        self._device_resolved: str | None = None
        self.init_seconds: float | None = None

    # --- capabilities (không init model) ------------------------------------
    def available(self) -> dict:
        cfg = self.config
        model_dir = self._model_dir()
        if not model_dir.is_dir():
            return {"available": False,
                    "reason": f"checkpoint '{cfg.model_name}' không có tại {model_dir}"}
        try:
            import paddle  # noqa: F401 — chỉ kiểm tra import được, không load model
            del paddle
        except Exception:  # noqa: BLE001 — paddle chưa import được
            return {"available": False, "reason": "paddle không import được"}
        return {"available": True, "reason": None}

    def _model_dir(self):
        from pathlib import Path
        return Path(self.config.model_dir) if self.config.model_dir else \
            _cache_root() / "official_models" / self.config.model_name

    # --- lifecycle -----------------------------------------------------------
    def initialize(self) -> RecModelCard:
        if self._card is not None:
            return self._card
        cfg = self.config
        if not cfg.model_name:
            raise RecInitError("model_name_missing", "config.model_name không được rỗng")
        model_dir = self._model_dir()
        # Pre-check checkpoint cache — KHÔNG tự download (ràng buộc Phase 07)
        if not model_dir.is_dir():
            raise RecInitError(
                "checkpoint_not_cached",
                f"checkpoint '{cfg.model_name}' không có tại {model_dir} — Phase 07 "
                "cấm tự động download; cần phê duyệt dependency (DECISION_LOG)",
                {"model_dir": str(model_dir)})
        TextRecognition = _import_text_recognition()
        device = self._resolve_device(cfg.device)
        checkpoint_sha = checkpoint_digest(model_dir)
        t0 = time.perf_counter()
        try:
            self._model = TextRecognition(model_name=cfg.model_name,
                                          model_dir=str(model_dir), device=device)
        except RecAdapterError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RecInitError(
                "init_failed",
                f"TextRecognition init thất bại: {type(exc).__name__}: {exc}",
                {"device": device, "model_name": cfg.model_name}) from exc
        self.init_seconds = round(time.perf_counter() - t0, 4)
        self._device_resolved = device
        self._card = RecModelCard(
            engine=self.name, model_name=cfg.model_name, framework="paddleocr",
            framework_version=self._paddleocr_version(),
            languages=("latin",),
            charset=("latin — tiếng Việt có dấu CHƯA verify (legacy comment "
                     "paddle_engine.py:6: mobile/server complement nhau)"),
            limits={"input": "một ảnh dòng chữ (h, w, 3) uint8",
                    "batch": "list[ndarray] — probe n=2 OK; trần chưa xác định"},
            resources={"device": device},
            checkpoint_sha256=checkpoint_sha, score_available=True, calibrated=False,
            notes=("PIL bị paddlex ignore silent — adapter refuse non-ndarray (probe)",
                   "rec_score là engine confidence chưa calibration",
                   "torch-preload workaround libiomp5md.dll (tiền lệ legacy)"))
        return self._card

    def close(self) -> None:
        self._card = None
        if self._model is None:
            return
        self._model = None
        gc.collect()
        try:
            import paddle
            paddle.device.cuda.empty_cache()
        except Exception:  # noqa: BLE001 — cleanup không được fail pipeline
            pass

    # --- inference -----------------------------------------------------------
    def run_batch(self, inputs) -> list:
        arrays = []
        for item in inputs:
            if not isinstance(item, RecInput):
                raise RecInferenceError(
                    "invalid_input_type", f"cần RecInput, nhận {type(item).__name__}")
            arrays.append(np.ascontiguousarray(item.array))
        t0 = time.perf_counter()
        try:
            raw = self._model.predict(arrays)
            results = list(raw) if raw is not None else []
        except Exception as exc:  # noqa: BLE001 — engine lỗi có cấu trúc
            raise RecInferenceError(
                "predict_failed",
                f"predict thất bại: {type(exc).__name__}: {exc}",
                {"n_inputs": len(arrays), "device": self._device_resolved}) from exc
        if len(results) != len(inputs):
            # paddlex SILENTLY drop input không hỗ trợ — không được xảy ra với
            # ndarray; nếu xảy ra = engine đổi hành vi ⇒ báo tường minh.
            raise RecInferenceError(
                "batch_size_mismatch",
                f"engine trả {len(results)} kết quả cho {len(inputs)} input "
                "(nghi ngờ input bị ignore silent)",
                {"n_inputs": len(inputs), "n_results": len(results)})
        per = (time.perf_counter() - t0) / max(len(inputs), 1)
        return [self._to_raw_result(item.key, res, item.array.shape, per)
                for item, res in zip(inputs, results)]

    def _to_raw_result(self, key: str, res, shape, per_seconds: float) -> RecRawResult:
        h, w = int(shape[0]), int(shape[1])
        try:
            text = res["rec_text"]
            score = res["rec_score"]
        except (KeyError, TypeError, IndexError) as exc:
            raise RecInferenceError(
                "unexpected_result_schema",
                f"TextRecResult thiếu khóa rec_text/rec_score: "
                f"{type(exc).__name__}: {exc}", {"key": key}) from exc
        if not isinstance(text, str):
            raise RecInferenceError(
                "unexpected_result_schema", f"rec_text không phải str: {type(text)}",
                {"key": key})
        warnings = ()
        try:
            s = float(score)
            confidence = s if np.isfinite(s) else None
            if confidence is None:
                warnings = ("score_non_finite_set_none",)
        except (TypeError, ValueError):
            confidence = None     # engine không public score ⇒ None, không bịa
        return RecRawResult(key=key, text=text, confidence=confidence,
                            input_size=(w, h), seconds=round(per_seconds, 6),
                            warnings=warnings)

    # --- helpers ---------------------------------------------------------------
    @property
    def resolved_device(self) -> str | None:
        return self._device_resolved

    def _resolve_device(self, requested: str) -> str:
        if requested and requested != "auto":
            return requested
        try:
            import paddle
            if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
                return "gpu:0"
        except Exception:  # noqa: BLE001 — không probe được ⇒ CPU an toàn
            pass
        return "cpu"

    @staticmethod
    def _paddleocr_version() -> str | None:
        try:
            import paddleocr
            return str(getattr(paddleocr, "__version__", None))
        except Exception:  # noqa: BLE001
            return None

    def gpu_memory_mb(self) -> dict | None:
        if self._device_resolved in (None, "cpu"):
            return None
        try:
            import paddle
            return {
                "allocated": round(paddle.device.cuda.memory_allocated() / 1e6, 1),
                "reserved": round(paddle.device.cuda.memory_reserved() / 1e6, 1),
            }
        except Exception:  # noqa: BLE001
            return None