"""VietOCR rec plug-in — Phase 07 (CANDIDATE engine, mặc định TẮT).

Isolation: core/aero KHÔNG được import `vietocr` (isolation test C29), nên
adapter này living NGOÀI core/aero và được inject vào rec stage qua
`adapters={"vietocr_rec": VietOcrRecAdapter(...)}` hoặc CLI `--engines vietocr`.
Registry core/aero giữ nguyên — plug-in tự đăng ký khi được import.

Hiện trạng (spec Phase 07 §6, AUDIT §10.2): VietOCR 0.3.13 installed trong
.venv-gpu nhưng UNDECLARED; weights bắt buộc qua SILVER_VIETOCR_WEIGHTS
(tiền lệ ocr_router.py:127 / hybrid_review.py:49-63); giá trị chưa từng
A/B trong repo ⇒ verdict còn mở (P4/P5). Adapter này KHÔNG tự download
weights/bất kỳ thứ gì — thiếu weights ⇒ available()=False + reason.

Legacy `core/ocr/hybrid_review.py` giữ nguyên không sửa (AUDIT §5 KEEP);
adapter là thin wrapper quanh `vietocr.tool.predictor.Predictor` cùng cách
dựng config (vgg_seq2seq, cnn.pretrained=False). Device: mặc định "cpu" —
A/B 22/12/2026 (.opencode/tmp/vietocr_gpu_ab.py, crop baogia thật, RTX A1000,
torch 2.14.1+cu130): GPU 70.2ms/crop CHẬM HƠN CPU 48.9ms/crop vì model nhỏ
predict từng crop đơn lẻ (overhead kernel/transfer dominat). Opt-in GPU qua
env SILVER_VIETOCR_DEVICE="gpu" hoặc config.device="auto" (probe torch.cuda);
kết quả nhận dạng cpu == cuda trên các crop đo (nhất quán số học).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import time
from dataclasses import dataclass
from pathlib import Path

from core.aero.regions.detection import sha256_json
from core.aero.recognizers.rec_adapters import (
    BaseRecAdapter,
    RecInferenceError,
    RecInitError,
    RecRawResult,
    register_recognizer,
)
from core.aero.recognizers.recognition import RecModelCard

WEIGHTS_ENV = "SILVER_VIETOCR_WEIGHTS"
DEVICE_ENV = "SILVER_VIETOCR_DEVICE"


@dataclass(frozen=True)
class VietOcrRecConfig:
    """Cấu hình adapter VietOCR — weights từ tham số hoặc env (không download)."""

    weights: str | None = None        # None ⇒ đọc env SILVER_VIETOCR_WEIGHTS
    # None ⇒ mặc định "cpu" theo bằng chứng A/B 22/12/2026 (vgg_seq2seq predict
    # từng crop đơn lẻ: RTX A1000 GPU 70.2ms/crop CHẬM HƠN CPU 48.9ms/crop —
    # overhead kernel/transfer dominat model nhỏ). Env SILVER_VIETOCR_DEVICE
    # ("cpu"/"gpu"/"auto") hoặc config.device="auto" để opt-in GPU/probe
    # torch.cuda. Giá trị "gpu"/"cuda" đi thẳng vào vietocr — thiếu CUDA sẽ
    # RecInitError tường minh, không fallback im lặng.
    device: str | None = None

    def resolve_weights(self) -> Path | None:
        raw = self.weights or os.environ.get(WEIGHTS_ENV)
        return Path(raw) if raw else None

    def resolve_device(self) -> str:
        """Mặc định cpu (A/B 22/12); env DEVICE_ENV override; "auto" ⇒ probe torch."""
        raw = self.device or os.environ.get(DEVICE_ENV) or "cpu"
        value = raw.strip().lower()
        if value in ("gpu", "cuda:0"):
            value = "cuda"
        if value in ("cpu", "cuda") or value.startswith("cuda:"):
            return value
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001 — torch hỏng ⇒ an toàn về CPU
            return "cpu"

    def config_hash(self) -> str:
        return sha256_json(self.to_dict())[:32]

    def to_dict(self) -> dict:
        weights = self.resolve_weights()
        return {"weights": str(weights) if weights else None,
                "device": self.device or "cpu"}


@register_recognizer
class VietOcrRecAdapter(BaseRecAdapter):
    """Adapter VietOCR vgg_seq2seq (optional fallback — mặc định không chạy)."""

    name = "vietocr_rec"

    def __init__(self, config: VietOcrRecConfig | None = None):
        super().__init__(config or VietOcrRecConfig())
        self._predictor = None
        self._device_resolved: str | None = None
        self.init_seconds: float | None = None

    @property
    def resolved_device(self) -> str | None:
        """Device thực đã resolve (rec_stage đọc property này cho cache key)."""
        return self._device_resolved

    # --- capabilities (không load model) ---------------------------------------
    def available(self) -> dict:
        if importlib.util.find_spec("vietocr") is None:
            return {"available": False, "reason": "vietocr không cài trong environment"}
        weights = self.config.resolve_weights()
        if weights is None:
            return {"available": False,
                    "reason": f"thiếu weights — đặt {WEIGHTS_ENV} hoặc config.weights"}
        if not weights.is_file():
            return {"available": False, "reason": f"weights không tồn tại: {weights}"}
        return {"available": True, "reason": None}

    # --- lifecycle ----------------------------------------------------------------
    def initialize(self) -> RecModelCard:
        if self._card is not None:
            return self._card
        probe = self.available()
        if not probe["available"]:
            raise RecInitError("vietocr_unavailable", probe["reason"] or "không khả dụng")
        weights = self.config.resolve_weights()
        device = self.config.resolve_device()
        t0 = time.perf_counter()
        try:
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor
            config = Cfg.load_config_from_name("vgg_seq2seq")
            config["device"] = device
            config["cnn"]["pretrained"] = False
            config["weights"] = str(weights)
            self._predictor = Predictor(config)
        except RecInitError:
            raise
        except Exception as exc:  # noqa: BLE001 — lỗi load có cấu trúc
            raise RecInitError(
                "init_failed",
                f"VietOCR Predictor init thất bại (device={device}): "
                f"{type(exc).__name__}: {exc}") from exc
        self._device_resolved = device
        self.init_seconds = round(time.perf_counter() - t0, 4)
        digest = hashlib.sha256()
        with weights.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        self._card = RecModelCard(
            engine=self.name, model_name=f"vietocr/vgg_seq2seq@{weights.name}",
            framework="vietocr", framework_version=None,  # version chưa probe
            languages=("vie",),
            charset="tiếng Việt (vgg_seq2seq Vietnamese) — độ phủ ký tự chưa "
                    "benchmark trong repo (P4/P5 mở)",
            limits={"input": "PIL Image RGB (adapter tự chuyển từ ndarray)",
                    "device": device},
            resources={"weights": str(weights), "device": device},
            checkpoint_sha256=digest.hexdigest(),
            score_available=True, calibrated=False,
            notes=("CANDIDATE engine — verdict lịch sử còn mở (AUDIT §10.2), "
                   "mặc định KHÔNG chạy trừ khi caller yêu cầu tường minh",
                   "confidence = return_prob của Predictor, chưa calibration",
                   "weights undeclared dependency — cần approval (A4) trước khi "
                   "đưa vào production"))
        return self._card

    def close(self) -> None:
        self._card = None
        self._predictor = None

    # --- inference ------------------------------------------------------------------
    def run_batch(self, inputs) -> list:
        from PIL import Image
        out = []
        for item in inputs:
            t0 = time.perf_counter()
            # VietOCR API nhận PIL — chuyển ndarray→PIL lossless (RGB uint8);
            # ghi chú: paddle refuse PIL còn VietOCR chỉ cần PIL.
            crop = Image.fromarray(item.array)
            try:
                text, prob = self._predictor.predict(crop, return_prob=True)
            except Exception as exc:  # noqa: BLE001
                raise RecInferenceError(
                    "predict_failed",
                    f"VietOCR predict thất bại: {type(exc).__name__}: {exc}",
                    {"key": item.key}) from exc
            try:
                confidence = float(prob)
            except (TypeError, ValueError):
                confidence = None
            if not isinstance(text, str):
                raise RecInferenceError(
                    "unexpected_result_schema",
                    f"VietOCR trả text không phải str: {type(text).__name__}",
                    {"key": item.key})
            out.append(RecRawResult(
                key=item.key, text=text, confidence=confidence,
                input_size=(int(item.array.shape[1]), int(item.array.shape[0])),
                seconds=round(time.perf_counter() - t0, 6), warnings=()))
        return out