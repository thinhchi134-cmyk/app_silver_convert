"""Tesseract rec adapter — Phase 07 (secondary MANDATORY, spec §6).

ISOLATION: core/aero KHÔNG được import core.ocr (isolation test C29) ⇒ adapter
này là Thin PORT của `core.ocr.tesseract_engine` (find_tesseract + lời gọi
CLI tsv), legacy TesseractReader giữ nguyên KHÔNG sửa (AUDIT §5 KEEP).

Khác legacy (có chủ đích, ghi rõ):
- Legacy lọc word theo `minimum=0.65` IM LẶNG (tesseract_engine.py:26,57) — V2
  giữ raw: `minimum` mặc định 0.0, mọi token dưới ngưỡng (khi caller đặt > 0)
  đều được ghi warning, text rỗng không bị nuốt thành "engine không đọc ra gì"
  một cách không phân biệt.
- psm mặc định 7 (một dòng chữ) — input của rec là DÒNG chữ từ region buffer,
  không phải trang; legacy dùng psm=3 cho cả tile.
- Nhiều dòng trong một crop: nối theo thứ tự tsv + warning "multiple_lines"
  (không cắt, không suy đoán region nào).

Availability: binary tìm qua PATH / Program Files (port find_tesseract) +
kiểm tra traineddata có đủ languages bằng `--list-langs` (gương legacy
tesseract_engine.py:32-35) — thiếu ⇒ available()=False, không crash.

Lỗi có cấu trúc: subprocess lỗi/thiếu binary ⇒ RecInferenceError/RecInitError;
timeout 60s/lần gọi (neo legacy).
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from core.aero.regions.detection import sha256_json
from core.aero.recognizers.rec_adapters import (
    BaseRecAdapter,
    RecInferenceError,
    RecInitError,
    RecRawResult,
    register_recognizer,
)
from core.aero.recognizers.recognition import RecModelCard


def find_tesseract() -> Path | None:
    """Port trung thực của core/ocr/tesseract_engine.py:12-22 (isolation:
    không import legacy)."""
    executable = shutil.which("tesseract")
    if executable:
        return Path(executable).resolve()
    for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        directory = os.environ.get(variable)
        if directory:
            path = Path(directory) / "Tesseract-OCR" / "tesseract.exe"
            if path.is_file():
                return path.resolve()
    return None


@dataclass(frozen=True)
class TesseractRecConfig:
    """Cấu hình adapter tesseract — mọi trường trong config_hash (cache key)."""

    languages: str = "vie+eng"     # neo legacy (ocr_router.py default)
    psm: int = 7                   # một dòng chữ (rec input là dòng)
    minimum: float = 0.0           # 0.0 = không lọc im lặng (khác legacy 0.65)
    timeout_seconds: int = 60

    def config_hash(self) -> str:
        return sha256_json(self.to_dict())[:32]

    def to_dict(self) -> dict:
        return {"languages": self.languages, "psm": self.psm,
                "minimum": self.minimum, "timeout_seconds": self.timeout_seconds}


@register_recognizer
class TesseractRecAdapter(BaseRecAdapter):
    """Adapter Tesseract CLI (tsv output) cho recognition dòng chữ."""

    name = "tesseract_rec"

    def __init__(self, config: TesseractRecConfig | None = None):
        super().__init__(config or TesseractRecConfig())
        self._executable: str | None = None
        self.init_seconds: float | None = None

    # --- capabilities (không chạy inference) ----------------------------------
    def available(self) -> dict:
        exe = find_tesseract()
        if exe is None:
            return {"available": False, "reason": "không tìm thấy tesseract binary"}
        try:
            langs = self._run(exe, "--list-langs").stdout.splitlines()
        except (OSError, subprocess.SubprocessError) as exc:
            return {"available": False, "reason": f"--list-langs lỗi: {exc}"}
        available = {line.strip() for line in langs}
        missing = set(self.config.languages.split("+")) - available
        if missing:
            return {"available": False,
                    "reason": f"thiếu traineddata: {', '.join(sorted(missing))}"}
        return {"available": True, "reason": None}

    def _run(self, executable, *args) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(executable), *args], capture_output=True, encoding="utf-8",
            errors="replace", check=True, timeout=self.config.timeout_seconds)

    # --- lifecycle -------------------------------------------------------------
    def initialize(self) -> RecModelCard:
        if self._card is not None:
            return self._card
        t0 = time.perf_counter()
        exe = find_tesseract()
        if exe is None:
            raise RecInitError("binary_not_found",
                               "không tìm thấy tesseract binary (PATH/Program Files)")
        # Kiểm tra languages trước khi inference (gương legacy __init__)
        available = self.available()
        if not available["available"]:
            raise RecInitError("languages_unavailable", available["reason"] or
                               "tesseract không khả dụng")
        self._executable = str(exe)
        self.init_seconds = round(time.perf_counter() - t0, 4)
        langs = tuple(self.config.languages.split("+"))
        self._card = RecModelCard(
            engine=self.name, model_name=f"tesseract/{self.config.languages}",
            framework="tesseract-cli", framework_version=None,  # không public version
            languages=langs,
            charset="traineddata của từng ngôn ngữ (vie/eng) — độ phủ charset tùy "
                    "bản install, chưa verify trong repo",
            limits={"psm": self.config.psm, "timeout_seconds": self.config.timeout_seconds,
                    "minimum_confidence_filter": self.config.minimum},
            resources={"executable": self._executable, "device": "cpu"},
            checkpoint_sha256=None,   # traineddata không hash trong Phase 07
            score_available=True, calibrated=False,
            notes=("confidence = mean word-conf tsv (engine scale 0..1, chưa "
                   "calibration)",
                   "minimum mặc định 0.0 — khác legacy 0.65 để giữ raw text",
                   "framework_version: tesseract không expose version qua API đã dùng"))
        return self._card

    def close(self) -> None:
        self._card = None
        self._executable = None

    # --- inference ---------------------------------------------------------------
    def run_batch(self, inputs) -> list:
        out = []
        for item in inputs:
            t0 = time.perf_counter()
            try:
                result = self._read_one(item)
            except RecInferenceError:
                raise
            except subprocess.SubprocessError as exc:
                raise RecInferenceError(
                    "tesseract_failed",
                    f"tesseract subprocess lỗi: {type(exc).__name__}: {exc}",
                    {"key": item.key}) from exc
            except OSError as exc:
                raise RecInferenceError(
                    "tesseract_failed", f"không chạy được tesseract: {exc}",
                    {"key": item.key}) from exc
            out.append(RecRawResult(
                key=item.key, text=result["text"], confidence=result["confidence"],
                input_size=result["input_size"],
                seconds=round(time.perf_counter() - t0, 6), warnings=result["warnings"]))
        return out

    def _read_one(self, item) -> dict:
        h, w = int(item.array.shape[0]), int(item.array.shape[1])
        from PIL import Image
        with TemporaryDirectory() as directory:
            path = Path(directory) / "crop.png"
            Image.fromarray(item.array).save(path)
            completed = self._run(self._executable, str(path), "stdout",
                                  "-l", self.config.languages, "--psm",
                                  str(self.config.psm), "tsv")
        words = []       # (text, conf, line_key)
        for row in csv.DictReader(StringIO(completed.stdout), delimiter="\t",
                                  quoting=csv.QUOTE_NONE):
            text = (row.get("text") or "").strip()
            if row.get("level") != "5" or not text:
                continue
            try:
                conf = float(row["conf"]) / 100.0
            except (TypeError, ValueError):
                conf = None
            key = tuple(row.get(f) for f in
                        ("page_num", "block_num", "par_num", "line_num"))
            words.append((text, conf, key))
        warnings = ()
        kept = [(t, c) for t, c, _ in words
                if c is None or c >= self.config.minimum]
        dropped = len(words) - len(kept)
        if dropped:
            warnings = warnings + (f"tokens_below_minimum:{dropped}",)
        line_keys = {k for _, _, k in words}
        if len(line_keys) > 1:
            warnings = warnings + ("multiple_lines",)
        confs = [c for _, c in kept if c is not None]
        confidence = sum(confs) / len(confs) if confs else None
        if not kept and words:
            # mọi token bị minimum lọc — engine ĐÃ đọc ra nhưng bị filter;
            # phân biệt với "engine không đọc ra gì" bằng warning tường minh.
            warnings = warnings + ("all_tokens_filtered",)
        return {"text": " ".join(t for t, _ in kept), "confidence": confidence,
                "input_size": (w, h), "warnings": warnings}