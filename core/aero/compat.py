"""Phase 11 — compat seam: AERO (V2) behind the legacy OCR contract.

Module này là CHỖ DUY NHẤT của AERO nhìn thấy object legacy `ocr` — và nhìn
qua INJECTION (legacy object được truyền vào từ điểm wiring `open_ocr`),
KHÔNG import `core.ocr`/`core.processing` (cấm bởi isolation, IsolationTests).
Hợp đồng giữ nguyên (AUDIT §7, MASTER_SPEC Phase 11 §6 B1–B9):

- B1 `open_ocr(mode, minimum, device, ...)` — chữ ký không đổi; wiring đặt tại
  `core/ocr/ocr_router.open_ocr` (một điểm chạm duy nhất).
- B2 rows: `{page_number, section_title:"OCR", content, provenance{stage:"ocr",
  model, confidence, bbox, coordinate_space, ...}}` + `provenance.aero` (V2).
- B4 lỗi tổng: adapter KHÔNG raise — V2 lỗi ⇒ fallback legacy per-image
  (MASTER_SPEC §10); legacy cũng lỗi ⇒ raise để `image_reader.read` map về
  shape `([], None, '... OCR failed: <Type>.', 'METADATA_ONLY', False)`.
- B5 chuỗi "No OCR text passed the confidence filter." do `image_reader.read`
  phát hành khi rows rỗng — adapter chỉ trả [] đúng cách.
- B6 `content_no_marks` khi no_marks (hàm bỏ dấu được INJECT từ wiring, không
  import legacy).
- B9 bundled runtime (`SILVER_BUNDLED_RUNTIME=1`) ⇒ KHÔNG BAO GIỜ V2.

Flag matrix (MASTER_SPEC §8, precedence: bundled > kill-switch > stage > default):
`SILVER_AERO_ENABLED` (tổng, mặc định false), `SILVER_AERO_LANGUAGE_ROUTING` (mặc định bật cùng AERO),
`SILVER_AERO_NO_DESKEW`. Kill-switch = đặt enabled=false, không cần rollback code.

Privacy: `run_ocr` mặc định `persist_content=False` (Amendment 7) — adapter
không bao giờ bật; chỉ ghi event in-process (không persist nội dung).
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from core.aero.controller import run_ocr
from core.aero.recognizers.recognition import RecognitionOptions

AERO_ENABLED_ENV = "SILVER_AERO_ENABLED"
BUNDLED_ENV = "SILVER_BUNDLED_RUNTIME"
ROUTING_ENV = "SILVER_AERO_LANGUAGE_ROUTING"
NO_DESKEW_ENV = "SILVER_AERO_NO_DESKEW"


@dataclass(frozen=True)
class AeroFlagResolution:
    """Kết quả phân giải flag matrix — tường minh, deterministic."""

    enabled: bool
    bundled: bool
    routing: bool
    deskew_first: bool
    reason: str
    lean: bool = False
    search_text_only: bool = False

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "bundled": self.bundled,
                "routing": self.routing, "deskew_first": self.deskew_first,
                "reason": self.reason, "lean": self.lean,
                "search_text_only": self.search_text_only}


def resolve_flags(env=None) -> AeroFlagResolution:
    """precedence: bundled > kill-switch > stage flags > defaults (B9/§8/§9)."""
    env = os.environ if env is None else env
    bundled = env.get(BUNDLED_ENV) == "1"
    enabled = env.get(AERO_ENABLED_ENV) == "1"
    routing = enabled and not bundled and env.get(ROUTING_ENV, "1") == "1"
    deskew_first = env.get(NO_DESKEW_ENV) != "1"
    if bundled:
        enabled, reason = False, "bundled_runtime_tesseract_only(B9)"
    elif not enabled:
        reason = "kill_switch"
    else:
        reason = "enabled"
    return AeroFlagResolution(enabled=enabled, bundled=bundled, routing=routing,
                              deskew_first=deskew_first, reason=reason,
                              lean=routing and env.get("SILVER_AERO_LEAN", "1") != "0",
                              search_text_only=enabled and env.get("SILVER_AERO_SEARCH_TEXT_ONLY", "1") != "0")


def resolve_recognition_options(flags: AeroFlagResolution,
                                env=None) -> RecognitionOptions:
    """Cấu hình mặc định cho app (V4 search-oriented): adaptive ladder,
    VietOCR primary (engine nhận dạng chính cho tiếng Việt), tesseract đối
    chiếu. PaddleOCR đã gỡ khỏi app (21/12/2026): detection dùng VLM grounding
    (det_vlm_ground), không còn paddle_rec. routing/deskew-first theo stage flags."""
    env = os.environ if env is None else env
    lean = flags.lean
    if flags.bundled:
        primary, fallbacks = "tesseract_rec", ()
    else:
        primary = "vietocr_rec"
        fallbacks = ["tesseract_rec"]
    return RecognitionOptions(
        policy="adaptive",
        lean=lean,
        search_text_only=flags.search_text_only,
        corroborate_letters=not lean,
        variant_retry_limit=1,
        primary_engine=primary,
        fallback_engines=tuple(fallbacks),
        language_routing=flags.routing,
        deskew_first_angle_deg=2.0 if flags.deskew_first else None,
    )


DEFAULT_VIETOCR_WEIGHTS = Path(__file__).resolve().parents[2] / "data/models/vgg_seq2seq.pth"


def _routing_adapters():
    """Use local weights only. Explicit operator configuration takes precedence."""
    from core.aero.recognizers.rec_adapters import create_recognizer
    adapters = {"tesseract_rec": create_recognizer("tesseract_rec")}
    try:
        from tools.aero_rec_vietocr import VietOcrRecConfig, WEIGHTS_ENV
    except ImportError as exc:
        import warnings
        warnings.warn(f"AERO không nạp được VietOCR: {exc}", RuntimeWarning)
        return adapters
    weights = os.environ.get(WEIGHTS_ENV) or str(DEFAULT_VIETOCR_WEIGHTS)
    adapters["vietocr_rec"] = create_recognizer("vietocr_rec", VietOcrRecConfig(weights=weights))
    return adapters


def _default_runner(path: str, *, recognition_options: RecognitionOptions):
    """run_ocr với default config — persist_content=False (Amendment 7).
    language_routing bật ⇒ inject adapter probe (routing không im lặng tắt);
    routing tắt ⇒ giữ nguyên chữ ký call cũ."""
    from core.aero.imaging.preprocessing import PreprocessingConfig
    kwargs = {}
    search = getattr(recognition_options, "search_text_only", False)
    lean = getattr(recognition_options, "lean", False)
    if search:
        from core.aero.controller import ControllerOptions
        # Recovery would schedule the deferred dimensions for OCR again.
        kwargs["options"] = ControllerOptions(run_recovery=False)
    if lean or search:
        from core.aero.decision.engine import DecisionOptions
        from core.aero.quality.verification import VerifyOptions
        kwargs.update(
            decision_options=DecisionOptions(enable_cross_region=not lean, lean=lean,
                                             search_text_only=search),
            verify_options=VerifyOptions(enable_vote=not lean, lean=lean, search_text_only=search))
    if lean:
        from core.aero.quality.recovery import RecoveryOptions
        kwargs.update(
            preprocessing_config=PreprocessingConfig(small_height=32, target_height=96,
                                                     max_variants=3),
            recovery_options=RecoveryOptions(enable_variant_retry=False,
                                             max_redetections=1, max_recognitions=1,
                                             max_reverify_calls=1))
    if getattr(recognition_options, "corroborate_letters", False):
        kwargs["preprocessing_config"] = PreprocessingConfig(
            small_height=40, target_height=144, max_variants=5,
            small_text_context=recognition_options.language_routing)
    if getattr(recognition_options, "language_routing", False):
        adapters = _routing_adapters()
        if adapters:
            return run_ocr(path, recognition_options=recognition_options,
                            adapters=adapters, **kwargs)
    return run_ocr(path, recognition_options=recognition_options, **kwargs)


_LLM_FIXER = None
_LLM_FIXER_BROKEN = False


def _llm_fixer():
    """DiacriticFixer (core/ai/ocr_diacritic) dùng chung trong tiến trình —
    C42: cùng cổng env với legacy reader (core/readers/image_reader.py):
    SILVER_OCR_LLM_DIACRITIC=1 mới bật; Ollama tắt/thiếu model thì bỏ cho cả
    tiến trình, giữ nguyên chữ OCR. KHÔNG có lexicon/dictionary ở đây — các
    cổng veto skeleton/chữ số (check_diacritic/check_fill) quyết định vá."""
    global _LLM_FIXER, _LLM_FIXER_BROKEN
    if os.environ.get("SILVER_OCR_LLM_DIACRITIC") != "1" or _LLM_FIXER_BROKEN:
        return None
    if _LLM_FIXER is None:
        try:
            from pathlib import Path
            from core.ai.ocr_diacritic import DiacriticFixer
            audit = os.environ.get("SILVER_OCR_LLM_AUDIT")
            _LLM_FIXER = DiacriticFixer(
                os.environ.get("SILVER_OCR_LLM_MODEL") or "qwen3.5:4b",
                audit_path=Path(audit) if audit else None,
                limit=int(os.environ.get("SILVER_OCR_LLM_LIMIT") or 0))
        except Exception:
            _LLM_FIXER_BROKEN = True
            return None
    return _LLM_FIXER


def _apply_llm_fix(rows, path):
    """Áp lớp correction LLM (gán dấu + tìm chữ khuyết) lên rows V2.
    Cổng tắt / thiếu Ollama / lỗi bất kỳ ⇒ trả rows nguyên bản — correction
    không bao giờ làm sập hay mất chữ OCR gốc (llm_before giữ trong provenance
    khi vá thành công)."""
    if any((row.get("provenance", {}).get("aero") or {}).get("decision")
           for row in rows or ()):
        return rows
    fixer = _llm_fixer()
    if fixer is None or not rows:
        return rows
    try:
        from core.ai.ocr_diacritic import fix_image
        fixed, _stats = fix_image(fixer, path, rows)
        return fixed or rows
    except Exception:
        return rows


class RowMapper:
    """ControllerResult.rows → row schema legacy (B2/B5/B6) + provenance.aero."""

    @staticmethod
    def map(result, *, minimum: float, no_marks: bool,
            accents_fn=None, page_number=None) -> tuple[list, int]:
        rows_out: list = []
        dropped = 0
        for r in (getattr(result, "rows", ()) or ()):
            text = str(r.get("text") or "")
            conf = r.get("confidence_raw")
            decision = (r.get("provenance") or {}).get("decision")
            # Preserve V3 evidence even below the legacy publication threshold.
            if not decision and ((conf is not None and conf < minimum)
                                 or not any(c.isalnum() for c in text)):
                dropped += 1
                continue
            bbox = r.get("bbox")
            aero = {
                "state": r.get("state"),
                "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "evidence_ref": (r.get("provenance") or {}).get("rec_id"),
                # region_id cho aero_search.jsonl (định danh vùng chữ).
                "region": r.get("region"),
            }
            # AERO V3 decision engine: mang classification/reason/candidates
            # ra provenance để export aero_unresolved.jsonl (không mất dữ liệu
            # chưa phân xử được — master prompt §14.4).
            if decision:
                aero["decision"] = decision
                if r.get("state") in ("review_required", "conflict", "unresolved"):
                    aero["unresolved"] = decision
            prov = {
                "stage": "ocr",
                "model": r.get("engine") or "aero",
                "confidence": conf,
                "bbox": tuple(float(v) for v in bbox) if bbox else None,
                "coordinate_space": "image_pixels",
                "aero": aero,
            }
            row = {"page_number": page_number, "section_title": "OCR",
                   "content": text, "provenance": prov}
            if no_marks and accents_fn is not None:
                row["content_no_marks"] = accents_fn(text)
            rows_out.append(row)
        return rows_out, dropped


def audit_aero_rows(rows) -> list:
    """Mutation guard (MASTER_SPEC Phase 11 §5, X2): row V2 verified bị downstream
    sửa mà không ghi provenance.downstream_edit ⇒ content_hash mismatch.
    BÁO CÁO, không chặn im lặng (không redesign module chuyển đổi)."""
    edited = []
    for row in rows or ():
        aero = (row.get("provenance") or {}).get("aero")
        if not isinstance(aero, dict):
            continue
        expected = aero.get("content_hash")
        if not expected:
            continue
        actual = hashlib.sha256(str(row.get("content") or "").encode("utf-8")).hexdigest()
        if actual != expected:
            edited.append({"content": row.get("content"),
                           "expected_hash": expected, "actual_hash": actual,
                           "downstream_edit_logged":
                               bool((row.get("provenance") or {}).get("downstream_edit"))})
    return edited


class LegacyCompatAdapter:
    """Duck-type object OCR legacy: image/pdf_page/pdf_image_retry + no_marks.

    - V2 lỗi (bất kỳ exception nào từ runner) ⇒ fallback legacy per-image +
      event in-process (không raise, không mất dấu im lặng ở tầng V2).
    - PDF được render thành PNG tạm có giới hạn kích thước, chạy V2 rồi
      đổi bbox về pdf_pixels_216dpi; lỗi hoặc không có chữ thì thử legacy.
    - EMF native (.emf) delegate legacy (V2 không xử lý vector native).
    """

    def __init__(self, legacy, *, minimum: float, no_marks: bool = False,
                 runner=None, accents_fn=None, flags: AeroFlagResolution | None = None,
                 env=None):
        self._legacy = legacy
        self._minimum = float(minimum)
        self._no_marks_default = bool(no_marks)
        self._runner = runner or _default_runner
        self._accents_fn = accents_fn
        self.flags = flags or resolve_flags(env)
        from dataclasses import replace
        self.recognition_options = replace(resolve_recognition_options(self.flags),
                                           output_minimum=self._minimum)
        self.events: list = []
        self._runs = 0
        self._fallbacks = 0

    # no_marks là attribute mutable của object legacy — property delegate để
    # fallback legacy và RowMapper luôn thấy cùng một giá trị (open_ocr set
    # ocr.no_marks trước khi build; default chỉ dùng khi legacy chưa có attr).
    @property
    def no_marks(self):
        return getattr(self._legacy, "no_marks", self._no_marks_default)

    @no_marks.setter
    def no_marks(self, value):
        self._legacy.no_marks = value

    def __getattr__(self, name):
        # regions/ensemble_readers/hybrid/... — delegate read-only sang legacy.
        return getattr(self._legacy, name)

    def image(self, source):
        if not self.flags.enabled or str(source).lower().endswith(".emf"):
            return self._legacy.image(source)
        self._runs += 1
        try:
            result = self._runner(str(source),
                                  recognition_options=self.recognition_options)
        except Exception as error:  # noqa: BLE001 — per-image fallback (§10)
            self._fallbacks += 1
            self.events.append({
                "kind": "aero_fallback",
                "image": os.path.basename(str(source)),
                "error": f"{type(error).__name__}: {error}",
            })
            return self._legacy.image(source)
        rows, dropped = RowMapper.map(result, minimum=self._minimum,
                                      no_marks=self.no_marks,
                                      accents_fn=self._accents_fn)
        self.events.append({"kind": "aero_run",
                            "image": os.path.basename(str(source)),
                            "state": str(getattr(result, "state", "")),
                            "rows": len(rows), "dropped_by_minimum": dropped})
        return _apply_llm_fix(rows, str(source))

    def pdf_page(self, page):
        return self._pdf(page, retry=False)

    def pdf_image_retry(self, page):
        return self._pdf(page, retry=True)

    def pdf_region(self, page, clip):
        """Read only this visible rectangle, in rotated PDF page coordinates."""
        if not self.flags.enabled:
            return []
        return self._pdf(page, retry=False, clip=clip)

    def _pdf(self, page, *, retry, clip=None):
        def legacy_read(page):
            return (self._legacy.pdf_image_retry if retry else self._legacy.pdf_page)(page)
        if not self.flags.enabled:
            return legacy_read(page)
        self._runs += 1
        page_number = page.number + 1
        try:
            import pymupdf

            bounds = page.rect if clip is None else page.rect & clip
            if bounds.is_empty:
                return []
            width, height = bounds.width, bounds.height
            # Bound full-page allocation, including unusually large CAD sheets.
            scale = (min(2.0, 2600 / max(width, height)) if retry else
                     min(3.0, 6000 / max(width, height),
                         math.sqrt(20_000_000 / (width * height))))
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                                    colorspace=pymupdf.csRGB, alpha=False, clip=clip)
            with TemporaryDirectory(prefix="silver-aero-pdf-") as directory:
                path = Path(directory) / "page.png"
                pixmap.save(str(path))
                render_path = str(path)
                result = self._runner(str(path), recognition_options=self.recognition_options)
            rows, dropped = RowMapper.map(
                result, minimum=self._minimum, no_marks=self.no_marks,
                accents_fn=self._accents_fn, page_number=page_number)
            for row in rows:
                meta = row["provenance"]
                bbox = meta.get("bbox")
                if (not bbox or len(bbox) != 4 or not all(math.isfinite(v) for v in bbox)
                        or not (0 <= bbox[0] < bbox[2] <= pixmap.width
                                and 0 <= bbox[1] < bbox[3] <= pixmap.height)):
                    raise ValueError("AERO returned an invalid PDF bounding box")
                # PyMuPDF raster bounds can have a nonzero origin (crop/rotation).
                meta.update(
                    bbox=tuple((v + (pixmap.x if i % 2 == 0 else pixmap.y)) * 3 / scale
                               for i, v in enumerate(bbox)),
                    coordinate_space="pdf_pixels_216dpi", pdf_render_scale=scale)
            if not rows and clip is None:
                raise ValueError("No AERO PDF text passed the confidence filter")
            self.events.append({"kind": "aero_run", "page_number": page_number,
                                "retry": retry, "rows": len(rows),
                                "dropped_by_minimum": dropped})
            return _apply_llm_fix(rows, render_path)
        except Exception as error:
            if clip is not None:
                # A full-page fallback here would duplicate the native layer.
                raise
            self._fallbacks += 1
            self.events.append({"kind": "aero_fallback", "page_number": page_number,
                                "retry": retry, "error": f"{type(error).__name__}: {error}"})
            return legacy_read(page)

    def stats(self) -> dict:
        return {"runs": self._runs, "fallbacks": self._fallbacks,
                "flags": self.flags.to_dict()}


def build_compat_ocr(legacy, *, minimum: float, no_marks: bool = False,
                     accents_fn=None, env=None, runner=None):
    """Điểm vào duy nhất cho wiring: trả legacy nguyên bản khi tắt (rollback
    = kill-switch, không cần thay code); trả adapter khi bật."""
    flags = resolve_flags(env)
    if not flags.enabled:
        return legacy
    return LegacyCompatAdapter(legacy, minimum=minimum, no_marks=no_marks,
                               runner=runner, accents_fn=accents_fn, flags=flags)
