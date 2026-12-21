"""VLM grounding detector adapter — thay thế paddle_ppocr_det trong app (21/12/2026).

Thay PaddleOCR detection bằng VLM Ollama local (qwen3.5): mỗi tile ảnh gửi nguyên
bản, model trả JSON {lines:[{text, box x1y1x2y2 chuẩn hóa 0-1000}]}. Adapter CHỈ
lấy box (detection thuần) — text do recognizer đọc lại từ crop, không tin text
grounding làm nội dung phát hành.

Sự thật probe đã neo (21/12/2026, .opencode/tmp/vlm_grounding_probe.py):
- qwen3.5:4b/9b grounding được với `think: False` (thinking model — thiếu cờ này
  content trả rỗng); temp 0, format=schema.
- Box chuẩn hóa 0-1000; độ lệch thực tế quan sát ≤ ~6% chiều cao ảnh trên CAD
  (box trôi trên/dưới nhãn có leader-line) ⇒ adapterpad box dư dả vì recognizer
  đọc lại crop anyway; pad quá chặt sẽ cắt chữ.
- 1.jpg: grounding thấy 6/8 nhãn GT kể cả `THANH NHÔM ĐỨNG` dọc phải và
  `THANH KÉO` đúng dấu — những vùng paddle det miss / OCR đọc sai; 3.jpg thấy
  `DÂY KÉO` (OCR miss hẳn).
- KHÔNG có score detection ⇒ score_available False, scores toàn None (không bịa).
- Ollama local-only qua core.ai.ai_client (127.0.0.1, chặn redirect, chặn :cloud).

HẠN CHẾ tài liệu hóa:
- Box lệch hệ thống có thể khiến crop chứa lẫn dòng kế bên khi pad; decision
  layer + recognizer xử lý (region gộp chỉ khi text giống nhau).
- Mỗi tile = một call Ollama ⇒ chậm hơn paddle det; cache InferenceCache của
  stage giảm chi phí chạy lại.
- Model thinking phải tắt think; thiếu model Ollama ⇒ DetectorInitError tường
  minh (không fallback im lặng sang engine khác).
"""
from __future__ import annotations

import base64
import io
import json
import os
import time

from PIL import Image

from core.ai.ai_client import OllamaClient
from core.aero.regions.detection import (
    RAW_ACCESS_VLM_GROUND,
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

DEFAULT_VLM_MODEL = "qwen3.5:4b"
VLM_MODEL_ENV = "SILVER_AERO_VLM_MODEL"
LONG_SIDE_CAP = 2048
NUM_PREDICT = 6000

GROUND_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["lines"],
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["text", "box"],
                "properties": {
                    "text": {"type": "string", "maxLength": 200},
                    "box": {"type": "array", "items": {"type": "number"},
                            "minItems": 4, "maxItems": 4},
                },
            },
        },
    },
}
GROUND_PROMPT = (
    "Mỗi dòng chữ nhìn thấy được trong ảnh là một phần tử. Với mỗi dòng, trả "
    "nguyên văn và box bao sát dòng chữ đó theo tọa độ chuẩn hóa 0-1000 "
    "(x1, y1, x2, y2) tính từ mép trái/trên của ảnh. Không gộp dòng, không bỏ "
    "dòng, không thêm dòng không có chữ."
)


def resolve_model(config: DetectorConfig) -> str:
    """Env thắng config; mặc định model local đã pull (không cloud)."""
    env = os.environ.get(VLM_MODEL_ENV, "").strip()
    if env:
        return env
    return DEFAULT_VLM_MODEL


@register_detector
class VlmGroundDetAdapter(BaseDetectorAdapter):
    """Adapter detection bằng grounding VLM Ollama (box chuẩn hóa 0-1000)."""

    name = "vlm_ground_det"

    def __init__(self, config: DetectorConfig | None = None):
        super().__init__(config)
        self._client: OllamaClient | None = None
        self._model: str = ""
        self.init_seconds: float | None = None

    # --- capabilities (không cần init model) --------------------------------
    def capabilities(self) -> DetectorCapabilities:
        return DetectorCapabilities(
            inputs=("ndarray",),
            batch_support=True,
            max_batch_size=None,
            devices=("local-ollama",),
            raw_access=RAW_ACCESS_VLM_GROUND,
            engine_filtering=False,
            coordinate_space="input-image",
            score_available=False,
            notes=(
                "box chuẩn hóa 0-1000, độ lệch probe ≤ ~6% chiều cao ảnh ⇒ pad box",
                "think phải False (qwen3.5 thinking model, thiếu cờ ⇒ content rỗng)",
                "không có score detection — scores toàn None",
                "text grounding bị bỏ (detection thuần; recognizer đọc lại crop)",
                "cần server Ollama local + model vision; không fallback im lặng",
            ),
        )

    # --- lifecycle -----------------------------------------------------------
    def initialize(self) -> DetectorIdentity:
        if self._identity is not None:
            return self._identity
        self._model = resolve_model(self.config)
        client = OllamaClient(self._model)
        t0 = time.perf_counter()
        try:
            client.check()  # vision capability + model local (không cloud)
            version = client.request("/api/version").get("version")
        except DetectorError:
            raise
        except Exception as exc:  # noqa: BLE001 — lỗi có cấu trúc
            raise DetectorInitError(
                "ollama_unavailable",
                f"không dùng được Ollama local cho {self._model}: "
                f"{type(exc).__name__}: {exc}",
                {"model": self._model}) from exc
        self._client = client
        self.init_seconds = round(time.perf_counter() - t0, 4)
        self._identity = DetectorIdentity(
            detector=self.name,
            model_name=self._model,
            framework="ollama",
            framework_version=version,
            checkpoint_sha256=None,
            raw_access=RAW_ACCESS_VLM_GROUND,
            score_available=False,
        )
        return self._identity

    def close(self) -> None:
        self._identity = None
        client, self._client = self._client, None
        if client is None:
            return
        try:
            client.unload()
        except (OSError, ValueError):
            pass

    # --- inference -----------------------------------------------------------
    def run_batch(self, inputs) -> list:
        client = self._client
        if client is None:
            raise DetectorInitError("not_initialized", "adapter chưa initialize()")
        out = []
        for item in inputs:
            if not isinstance(item, DetectorInput):
                raise DetectorInferenceError(
                    "invalid_input_type", f"cần DetectorInput, nhận {type(item).__name__}")
            t0 = time.perf_counter()
            payload = self._payload(item.array)
            try:
                response = client.request("/api/chat", payload, timeout=600)
            except DetectorError:
                raise
            except Exception as exc:  # noqa: BLE001 — mạng/timeout có cấu trúc
                raise DetectorInferenceError(
                    "ollama_request_failed",
                    f"gọi Ollama thất bại: {type(exc).__name__}: {exc}",
                    {"key": item.key}) from exc
            raw = (response.get("message") or {}).get("content") or ""
            try:
                data = json.loads(raw)
                lines = data["lines"]
                if not isinstance(lines, list):
                    raise ValueError("lines không phải list")
            except (ValueError, KeyError, TypeError) as exc:
                raise DetectorInferenceError(
                    "invalid_schema",
                    f"response grounding không theo schema: {exc}",
                    {"key": item.key, "raw_head": raw[:120]}) from exc
            out.append(self._to_raw_result(item.key, lines, item.array.shape,
                                           round(time.perf_counter() - t0, 6)))
        return out

    # --- helpers ---------------------------------------------------------------
    def _payload(self, array) -> dict:
        image = Image.fromarray(array)
        width, height = image.size
        scale = min(1.0, LONG_SIDE_CAP / max(width, height))
        if scale < 1.0:
            image = image.resize((max(1, int(width * scale)),
                                  max(1, int(height * scale))), Image.LANCZOS)
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=90)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return {
            "model": self._model, "stream": False, "format": GROUND_SCHEMA,
            "keep_alive": "5m", "think": False,
            "options": {"temperature": 0, "num_predict": NUM_PREDICT, "num_ctx": 8192},
            "messages": [{"role": "user", "content": GROUND_PROMPT,
                          "images": [encoded]}],
        }

    def _to_raw_result(self, key: str, lines, shape, seconds: float) -> DetectorRawResult:
        height, width = int(shape[0]), int(shape[1])
        polygons = []
        scores = []
        warnings = ()
        for line in lines:
            box = line.get("box")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                warnings = warnings + ("box_bad_schema_skipped",)
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in box)
            except (TypeError, ValueError):
                warnings = warnings + ("box_non_numeric_skipped",)
                continue
            x1, y1, x2, y2 = (min(max(x1, 0.0), 1000.0), min(max(y1, 0.0), 1000.0),
                              min(max(x2, 0.0), 1000.0), min(max(y2, 0.0), 1000.0))
            left, top = x1 / 1000.0 * width, y1 / 1000.0 * height
            right, bottom = x2 / 1000.0 * width, y2 / 1000.0 * height
            bw, bh = right - left, bottom - top
            if bw <= 0.0 or bh <= 0.0 or (bw < 2.0 and bh < 2.0):
                # box grounding rỗng/quá nhỏ cả hai chiều trước pad — không phải
                # dòng chữ thật; box mảnh một chiều (vd 2x1) vẫn giữ để pad rồi
                # recognizer quyết định
                warnings = warnings + ("box_degenerate_skipped",)
                continue
            pad_x = max(4.0, 0.3 * bw)
            pad_y = max(6.0, 0.5 * bh)
            left = max(0.0, left - pad_x)
            top = max(0.0, top - pad_y)
            right = min(float(width), right + pad_x)
            bottom = min(float(height), bottom + pad_y)
            if right - left < 4.0 or bottom - top < 4.0:
                warnings = warnings + ("box_degenerate_skipped",)
                continue
            polygons.append(((left, top), (right, top), (right, bottom), (left, bottom)))
            scores.append(None)
        if warnings:
            warnings = tuple(dict.fromkeys(warnings))
        return DetectorRawResult(
            key=key, polygons=tuple(polygons), scores=tuple(scores),
            input_size=(width, height), seconds=seconds, warnings=warnings)