"""PP-OCRv5 detection-only adapter — Phase 03 (Task 4).

Bọc `paddleocr.TextDetection` — PUBLIC API top-level export (probe 1, 18/12/2026:
detection-only predictor, KHÔNG init recognition model; signature
`TextDetection(*, limit_side_len, limit_type, thresh, box_thresh, unclip_ratio,
input_shape, model_name=, model_dir=, device=, **common_args)`).
KHÔNG đụng `core/ocr/paddle_engine.py` (legacy PaddleReader giữ nguyên — spec §7:
wrap/reference, không modify).

Sự thật probe đã neo (không fabricate):
- Input: chỉ `numpy.ndarray` và `str` path; **PIL bị paddlex SILENTLY IGNORE**
  ("Not supported input data type ... has been ignored") ⇒ adapter refuse input
  không phải ndarray NGAY từ contract DetectorInput (không risk im lặng mất dữ liệu).
- Output: `TextDetResult` keys = [dt_polys, dt_scores, input_img, input_path,
  page_index]; KHÔNG có raw probability map ⇒ raw_access = "engine-filtered".
- Polygon theo KHÔNG GIAN ẢNH ĐẦU VÀO: limit_side_len=600 trên ảnh 1600×1200 vẫn
  trả polygon về input space (probe 2: bbox ratio ≈ 1.97 so với limit 2400) —
  engine tự rescale về; adapter KHÔNG tự compensate resize, chỉ chuyển tiếp.
- `input_img` trong result là MẢNG PIXEL đầu vào — adapter KHÔNG copy/persist.
- Default model của TextDetection = PP-OCRv6_medium_det (CHƯA cache) ⇒ config bắt
  buộc model_name="PP-OCRv5_server_det" (checkpoint duy nhất đã cache, 218MB).
- Default preprocessor model = DetResizeForTest resize_long=960 ⇒ limit_side_len
  phải truyền TƯỜNG MINH (neo legacy 2400/"max"), không thì tile bị downscale
  âm thầm trong engine.
- thresh=0.3 / box_thresh=0.6 / unclip_ratio=1.5 = default DBPostProcess trong
  config checkpoint (inference.yml, verified 18/12/2026).

HẠN CHẾ tài liệu hóa (không dấu):
- torch-phải-preload-paddle workaround (libiomp5md.dll) — tiền lệ
  paddle_engine.py:15-21 [verified]; adapter làm cùng, ghi rõ.
- CUDNN: paddle build 9.9 vs máy 9.5 (warning probe 2) — chạy được, ghi nhận
  rủi ro tương thích trong benchmark report.
- Không truy cập private PaddleX internals (bài học AUDIT D6 drawing.py:102-104).
- Checkpoint KHÔNG tự download: pre-check thư mục cache
  (`PADDLE_PDX_CACHE_HOME` hoặc ~/.paddlex/official_models/<model_name>,
  paddlex/utils/cache.py:29 [verified]) trước khi init; thiếu ⇒ DetectorInitError
  "checkpoint_not_cached" (ràng buộc Phase 03: no automatic downloads).
"""
from __future__ import annotations

import gc
import hashlib
import os
import time
from pathlib import Path

import numpy as np

from core.aero.regions.detection import (
    RAW_ACCESS_ENGINE_FILTERED,
    DetectorCapabilities,
    DetectorConfig,
    DetectorIdentity,
)
from core.aero.regions.detectors import (
    BaseDetectorAdapter,
    DetectorError,
    DetectorInferenceError,
    DetectorInitError,
    DetectorInput,
    DetectorRawResult,
    register_detector,
)

SCORE_SEMANTICS = ("db_detection_score — engine-filtered (sau thresh/box_thresh của "
                   "DBPostProcess; KHÔNG phải raw probability)")

_PADDLEOCR = None            # lazy: class TextDetection sau initialize()
_IMPORT_LOCK_FAILED = False  # ghi nhớ import fail để không retry im lặng


def checkpoint_digest(model_dir):
    """Hash relative names and bytes of all local checkpoint files, streaming."""
    root = Path(model_dir)
    digest = hashlib.sha256()
    files = sorted(p for p in root.rglob('*') if p.is_file())
    if not files:
        raise DetectorInitError('checkpoint_empty', 'Local checkpoint directory is empty')
    for p in files:
        digest.update(p.relative_to(root).as_posix().encode('utf-8') + b'\0')
        digest.update(str(p.stat().st_size).encode('ascii') + b'\0')
        with p.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


def _cache_root() -> Path:
    """Gương paddlex/utils/cache.py:29 — PADDLE_PDX_CACHE_HOME hoặc ~/.paddlex."""
    env = os.environ.get("PADDLE_PDX_CACHE_HOME")
    if env:
        return Path(env)
    return Path.home() / ".paddlex"


def _import_paddleocr():
    """Import paddleocr với torch-preload workaround (previously paddle_engine.py).
    Import 1 lần; lỗi ⇒ DetectorInitError có cấu trúc, không để traceback thô."""
    global _PADDLEOCR, _IMPORT_LOCK_FAILED
    if _PADDLEOCR is not None:
        return _PADDLEOCR
    if _IMPORT_LOCK_FAILED:
        raise DetectorInitError("paddle_import_failed",
                                "lỗi import paddleocr trước đó trong process này")
    try:
        import torch  # noqa: F401 — preload workaround libiomp5md.dll (D6 precedent)
        from paddleocr import TextDetection
    except Exception as exc:  # noqa: BLE001 — mọi lỗi import đều có cấu trúc
        _IMPORT_LOCK_FAILED = True
        raise DetectorInitError(
            "paddle_import_failed",
            f"không import được paddleocr: {type(exc).__name__}: {exc}") from exc
    _PADDLEOCR = TextDetection
    return _PADDLEOCR


@register_detector
class PaddlePPDetAdapter(BaseDetectorAdapter):
    """Adapter PP-OCRv5 detection-only (paddleocr.TextDetection)."""

    name = "paddle_ppocr_det"

    def __init__(self, config: DetectorConfig | None = None):
        super().__init__(config)
        self._model = None
        self._device_resolved: str | None = None
        self.init_seconds: float | None = None
        self._framework_version: str | None = None

    # --- capabilities (không cần init model) --------------------------------
    def capabilities(self) -> DetectorCapabilities:
        notes = [
            "PIL input bị paddlex ignore silently — adapter refuse non-ndarray (probe 1)",
            "raw probability map không public — output đã qua DBPostProcess (probe 1)",
            "polygon trả về theo không gian ảnh đầu vào, engine tự rescale (probe 2)",
            "limit_side_len mặc định model = 960 (DetResizeForTest) — adapter luôn truyền tường minh",
        ]
        devices = ["cpu"]
        try:
            import paddle  # noqa: F401 — chỉ kiểm tra compiled-CUDA flag, không load model
            if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
                devices.insert(0, "gpu:0")
        except Exception:  # noqa: BLE001 — paddle chưa import được: khai báo tối thiểu
            notes.append("paddle không import được tại thời điểm gọi capabilities()")
        return DetectorCapabilities(
            inputs=("ndarray",),
            batch_support=True,
            max_batch_size=None,        # probe batch=2 OK; trần chưa xác định
            devices=tuple(devices),
            raw_access=RAW_ACCESS_ENGINE_FILTERED,
            engine_filtering=True,
            coordinate_space="input-image",
            score_available=True,
            notes=tuple(notes),
        )

    # --- lifecycle -----------------------------------------------------------
    def initialize(self) -> DetectorIdentity:
        if self._identity is not None:
            return self._identity
        cfg = self.config
        if not cfg.model_name:
            raise DetectorInitError("model_name_thiếu", "config.model_name không được rỗng")
        # Pre-check checkpoint cache — KHÔNG tự download (ràng buộc Phase 03)
        model_dir = Path(cfg.model_dir) if cfg.model_dir else \
            _cache_root() / "official_models" / cfg.model_name
        if not model_dir.is_dir():
            raise DetectorInitError(
                "checkpoint_not_cached",
                f"checkpoint '{cfg.model_name}' không có tại {model_dir} — Phase 03 cấm "
                "tự động download; cần phê duyệt dependency (DECISION_LOG)",
                {"model_dir": str(model_dir)})
        TextDetection = _import_paddleocr()
        device = self._resolve_device(cfg.device)
        checkpoint_sha = checkpoint_digest(model_dir)
        t0 = time.perf_counter()
        try:
            self._model = TextDetection(
                model_name=cfg.model_name,
                model_dir=str(model_dir),
                device=device,
                limit_side_len=int(cfg.limit_side_len),
                limit_type=str(cfg.limit_type),
                thresh=float(cfg.thresh),
                box_thresh=float(cfg.box_thresh),
                unclip_ratio=float(cfg.unclip_ratio),
            )
        except DetectorError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DetectorInitError(
                "init_failed",
                f"TextDetection init thất bại: {type(exc).__name__}: {exc}",
                {"device": device, "model_name": cfg.model_name}) from exc
        self.init_seconds = round(time.perf_counter() - t0, 4)
        self._device_resolved = device
        self._framework_version = self._paddleocr_version()
        self._identity = DetectorIdentity(
            detector=self.name,
            model_name=cfg.model_name,
            framework="paddleocr",
            framework_version=self._framework_version,
            checkpoint_sha256=checkpoint_sha,
            raw_access=RAW_ACCESS_ENGINE_FILTERED,
            score_available=True,
        )
        return self._identity

    def close(self) -> None:
        self._identity = None
        self.__dict__.pop('_cache_session', None)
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
        # init + non-empty đã được BaseDetectorAdapter.detect_batch kiểm tra
        arrays = []
        for item in inputs:
            if not isinstance(item, DetectorInput):
                raise DetectorInferenceError(
                    "invalid_input_type", f"cần DetectorInput, nhận {type(item).__name__}")
            arrays.append(np.ascontiguousarray(item.array))
        t0 = time.perf_counter()
        try:
            raw = self._model.predict(arrays)
            results = list(raw) if raw is not None else []
        except Exception as exc:  # noqa: BLE001 — engine lỗi có cấu trúc
            raise DetectorInferenceError(
                "predict_failed",
                f"predict thất bại: {type(exc).__name__}: {exc}",
                {"n_inputs": len(arrays), "device": self._device_resolved}) from exc
        if len(results) != len(inputs):
            # paddlex SILENTLY drop input không hỗ trợ — không bao giờ được xảy ra
            # với ndarray; nếu xảy ra = engine đổi hành vi ⇒ báo tường minh.
            raise DetectorInferenceError(
                "batch_size_mismatch",
                f"engine trả {len(results)} kết quả cho {len(inputs)} input "
                "(nghi ngờ input bị ignore silent)",
                {"n_inputs": len(inputs), "n_results": len(results)})
        per = (time.perf_counter() - t0) / max(len(inputs), 1)
        out = []
        for item, res in zip(inputs, results):
            out.append(self._to_raw_result(item.key, res, item.array.shape, per))
        return out

    # --- helpers ---------------------------------------------------------------
    def _to_raw_result(self, key: str, res, shape, per_seconds: float) -> DetectorRawResult:
        h, w = int(shape[0]), int(shape[1])
        try:
            polys_raw = res["dt_polys"]
            scores_raw = res["dt_scores"]
        except (KeyError, TypeError, IndexError) as exc:
            raise DetectorInferenceError(
                "unexpected_result_schema",
                f"TextDetResult thiếu khóa dt_polys/dt_scores: {type(exc).__name__}: {exc}",
                {"key": key}) from exc
        polys_raw = list(polys_raw) if polys_raw is not None else []
        scores_list = list(scores_raw) if scores_raw is not None else []
        if len(scores_list) != len(polys_raw):
            raise DetectorInferenceError(
                "schema_mismatch",
                f"dt_scores ({len(scores_list)}) khác dt_polys ({len(polys_raw)})",
                {"key": key})
        warnings = ()
        polygons = []
        scores = []
        for poly, score in zip(polys_raw, scores_list):
            arr = np.asarray(poly, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise DetectorInferenceError(
                    "schema_mismatch",
                    f"polygon shape không lệ (h,2): {arr.shape}", {"key": key})
            polygons.append(tuple((float(x), float(y)) for x, y in arr))
            try:
                s = float(score)
                scores.append(s if np.isfinite(s) else None)
                if not np.isfinite(s):
                    warnings = warnings + ("score_non_finite_set_none",)
            except (TypeError, ValueError):
                scores.append(None)     # engine không public score ⇒ None, không bịa
        return DetectorRawResult(
            key=key, polygons=tuple(polygons), scores=tuple(scores),
            input_size=(w, h), seconds=round(per_seconds, 6), warnings=warnings)

    @property
    def resolved_device(self) -> str | None:
        """Device thực đã resolve sau initialize() (\"auto\" → gpu:0/cpu)."""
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
        """(allocated, reserved) MB — None nếu không phải GPU / paddle không đọc được."""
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
