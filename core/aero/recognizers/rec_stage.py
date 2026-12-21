"""Recognition stage — Phase 07: nhận dạng region từ variant buffer Phase 06.

Luồng: PreprocessingResult (buffers in-process) → engine pool (lazy init,
available-check) → ladder theo policy → InferenceCache (rec_cache_key đủ chiều
danh tính) → adapter.recognize → RecCandidate (raw text nguyên văn) →
agreement grouping (folded distance) → RegionSummary + report.

POLICY (spec Phase 07 §8 — không chạy mọi engine mọi vùng):
- primary_only : engine primary × variant đầu (original). Một rung.
- adaptive     : primary × original; nếu lỗi/rỗng/yếu (retry_below_confidence
  khi được set — mặc định None = không bịa threshold) ⇒ thử variant phái sinh
  (tối đa variant_retry_limit) ⇒ rồi mới đến fallback engines × original.
  Dừng ở rung đầu tiên cho candidate chấp nhận được.
- bounded_compare: MỌI engine × original (benchmark có kiểm soát — trần
  max_engine_calls_per_region), không escalation.

NGUYÊN TẮC BUDGET (hard kiểm tra THUẦN SỐ HỌC trước khi launch, C26):
- max_regions / max_inference_calls / max_engine_calls_per_region (hard):
  cache hit KHÔNG tốn engine call; phần vượt bị cắt tường minh
  (budget_skipped, state=PARTIAL). Advisory: inference_time_budget_seconds —
  ghi, không cắt.

BẤT BIẾN (spec Phase 07 §1/§12, có test):
- confidence_calibrated LUÔN None khi chưa calibration; raw confidence KHÔNG
  tham gia xếp hạng cross-engine (ranking_formula neutral trong report).
- Text engine giữ nguyên văn (không strip/normalize/sửa ở đây).
- Region không đọc được ⇒ status unreadable + review_required — KHÔNG bịa text.
- Adapter lỗi có cấu trúc ⇒ event + rung kế tiếp; pipeline không crash
  (fallback legacy là quyết định consumer, spec §10).

AGREEMENT: gom candidate cùng region theo greedy clustering trên
skeleton_distance ≤ agreement_threshold (mặc định 0.0 = skeleton khớp tuyệt
đối, representative là member đầu — khoảng cách không bắc cầu qua representative
được ghi là limitation). consensus = candidate theo ranking neutral
(-kích thước group, thứ tự engine pool, thứ tự variant original-first, rung).

KHÁC: không arbitration/merge candidates (Phase 08); adapter inject từ caller
không bị stage close (caller owns); pixel chỉ sống trong PreprocessingResult.
"""
from __future__ import annotations
import unicodedata
import hashlib
from collections import Counter

import re
import time
from collections import OrderedDict
from dataclasses import replace
from uuid import uuid4

from core.aero.regions.detection import sha256_json
from core.aero.recognizers.inference_cache import InferenceCache
from core.aero.recognizers.langdetect import detect_language
from core.aero.recognizers.rec_adapters import (
    BaseRecAdapter,
    RecAdapterError,
    RecInput,
    create_recognizer,
)
from core.aero.recognizers.recognition import (
    ALIGNMENT_METHOD,
    POLICY_ADAPTIVE,
    POLICY_BOUNDED_COMPARE,
    POLICY_PRIMARY_ONLY,
    RawRecText,
    RecCandidate,
    RecExecutionReport,
    RecognitionBudget,
    RecognitionOptions,
    RecognitionResult,
    RegionSummary,
    rec_cache_key,
)
from core.aero.recognizers.textutil import fold, skeleton_distance
from core.aero.types import AeroEvent, EventLevel, ProcessingState

STAGE = "recognition"


def _ev(level: EventLevel, code: str, message: str, detail: dict | None = None) -> AeroEvent:
    return AeroEvent(STAGE, level, code, message, detail)


def _letter_consensus(candidates):
    """Choose only a raw reading. Compare punctuation-free edges for support."""
    if len(candidates) < 3 or len({c.engine for c in candidates}) < 2:
        return None
    texts = [unicodedata.normalize("NFC", c.text.strip()) for c in candidates]
    if len(set(texts)) != len(texts):
        return None

    def letters(text):
        return text and all(ch.isalpha() or ch.isspace() for ch in text)

    def marks(text):
        return sum(bool(unicodedata.combining(ch)) or ch in "??"
                   for ch in unicodedata.normalize("NFD", text))

    def supports(short, full):
        short = short.strip(" .,'-|?")
        if not letters(short):
            return False
        source, target = fold(short).split(), fold(full).split()
        if len(source) != len(target):
            return False
        for src, dst in zip(source, target):
            stream = iter(dst)
            if len(dst) - len(src) > 1 or not all(ch in stream for ch in src):
                return False
        return True

    first = texts[0]
    if not letters(first):
        return None
    for candidate, text in zip(candidates[1:], texts[1:]):
        if (letters(text) and marks(text) >= marks(first)
                and len(fold(text)) > len(fold(first))
                and all(supports(other, text) for other in texts)):
            return candidate.rec_id
    return None


def _tone_base(text):
    # Keep vowel shape (ô vs o, ư vs u); only compare tone changes.
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if c not in "\u0300\u0301\u0303\u0309\u0323")


def _word_views(image, text, first):
    """Isolate ambiguous words only when whitespace agrees with both decoders."""
    import cv2
    import numpy as np
    words, previous = text.split(), first.split()
    if (image is None or len(words) != len(previous) or not 2 <= len(words) <= 10
            or not all(w.isalpha() for w in words) or " ".join(words) != text):
        return
    height, width = image.shape[:2]
    if not 16 <= height <= 48 or not 3*height <= width <= 1600:
        return
    ink = image.mean(axis=2) < 120
    ink[ink.mean(axis=1) > .8] = False
    columns = np.flatnonzero(ink.any(axis=0))
    runs = np.split(columns, np.flatnonzero(np.diff(columns) >= max(4, round(height*.16))) + 1)
    if len(runs) != len(words):
        return
    for i, (word, before, run) in enumerate(zip(words, previous, runs)):
        if word == before or len(word) < 3 or fold(word) != fold(before):
            continue
        views = []
        for fraction in (.065, .13):
            pad = max(1, round(height*fraction))
            crop = image[:, max(0, run[0]-pad):min(width, run[-1]+1+pad)]
            big = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            views.append(cv2.dilate(big, np.ones((3, 3), np.uint8)))
        if not np.array_equal(*views):
            yield i, views


def _digits(text: str) -> tuple:
    """Chuỗi chữ số (dạng số có phân cách) để guard chữ số của language routing."""
    return tuple(re.findall(r"\d+(?:\.\d+)*", text))


def _fold_nospace(text: str) -> str:
    """Skeleton bỏ dấu + bỏ mọi khoảng trắng — so sánh cấp từ không bị nhiễu
    bởi spacing engine ('/ m2' vs '/m2' là cùng một từ)."""
    return fold(text).replace(" ", "")


class _Engine:
    """Một engine trong pool kèm danh tính đã resolve sau init."""

    def __init__(self, name: str, adapter: BaseRecAdapter, order: int):
        self.name = name
        self.adapter = adapter
        self.order = order
        self.card = None
        self.engine_key = ""
        self.config_hash = ""
        self.device = ""
        self.init_seconds: float | None = None

    def init(self) -> None:
        t0 = time.perf_counter()
        self.card = self.adapter.initialize()
        self.init_seconds = round(time.perf_counter() - t0, 4)
        self.engine_key = self.card.identity_key()
        if self.card.checkpoint_sha256 is None:
            # Checkpoint không hash được (vd traineddata) — chỉ reuse trong
            # session adapter đã load (gương detect_stage).
            if not hasattr(self.adapter, "_cache_session"):
                self.adapter._cache_session = uuid4().hex
            self.engine_key += ":" + self.adapter._cache_session
        cfg = getattr(self.adapter, "config", None)
        self.config_hash = (cfg.config_hash() if hasattr(cfg, "config_hash")
                            else sha256_json({})[:32])
        self.device = str(getattr(self.adapter, "resolved_device", None)
                          or (self.card.resources or {}).get("device") or "")


def _variants_by_region(preprocess_result) -> "OrderedDict[str, list]":
    grouped: OrderedDict[str, list] = OrderedDict()
    for v in preprocess_result.variants:
        grouped.setdefault(v.region, []).append(v)
    for region, vs in grouped.items():
        # original trước — sort ổn định, chỉ để chắc chắn bất kể thứ tự nguồn
        grouped[region] = sorted(vs, key=lambda v: 0 if v.operation == "original" else 1)
    return grouped


def _content_identity(variant) -> str:
    return f"rec-v1:{variant.image_sha256}:{tuple(variant.size)}:{variant.operation}"


def summarize_region(region_key: str, region_candidates: list, region_failed: list,
                     engines: list, threshold: float,
                     region_empty: tuple = ()) -> RegionSummary:
    """Gom agreement + alignment vs_best + consensus theo ranking neutral.

    - alignment.vs_best = skeleton_distance (edit distance unit-cost trên
      chuỗi đã fold) nhỏ nhất tới MỘT candidate khác cùng region (None khi
      không có candidate nào khác) — method ghi "edit_distance_folded".
    - agreement_group: greedy clustering theo representative (member đầu) với
      skeleton_distance ≤ agreement_threshold (mặc định 0.0 = cùng skeleton
      tuyệt đối); group ≥2 member mới mang id, singleton = None.
    - consensus: min theo (-kích thước group, -số chuỗi giống hệt, vị trí rung đã xếp hạng
      (engine.order, variant original-first, rung index)) — raw confidence
      KHÔNG tham gia.

    Trả về (RegionSummary, list[RecCandidate] đã gắn alignment + agreement_group).
    """
    n = len(region_candidates)
    folded = [fold(c.text) for c in region_candidates]
    # alignment vs_best
    aligned = []
    for i, c in enumerate(region_candidates):
        best = None
        for j, other in enumerate(region_candidates):
            if i == j:
                continue
            d = skeleton_distance(c.text, other.text)
            if best is None or d < best:
                best = d
        aligned.append({"vs_best": best, "method": ALIGNMENT_METHOD,
                        "_candidate": c})
    # greedy agreement clustering
    group_of: list = [None] * n
    groups: "OrderedDict[str, list]" = OrderedDict()
    representatives: list = []
    for i, f in enumerate(folded):
        placed = False
        for gi, rep in enumerate(representatives):
            if skeleton_distance(f, rep) <= threshold:
                group_of[i] = gi
                placed = True
                break
        if not placed:
            gi = len(representatives)
            representatives.append(f)
            group_of[i] = gi
    members: "dict[int, list]" = {}
    for i, gi in enumerate(group_of):
        members.setdefault(gi, []).append(i)
    # id group: chỉ group ≥2 member; id tất định theo thứ tự xuất hiện
    gid_by_index = {}
    counter = 0
    for gi, idxs in members.items():
        if len(idxs) >= 2:
            counter += 1
            gid_by_index[gi] = f"{region_key}#g{counter:02d}"
    candidates_out = [_replace_candidate(region_candidates[i], item["vs_best"],
                                         gid_by_index.get(group_of[i]))
                      for i, item in enumerate(aligned)]
    agreement_groups = {gid_by_index[gi]: tuple(candidates_out[i].rec_id
                                                for i in idxs)
                        for gi, idxs in members.items() if gi in gid_by_index}
    # ranking neutral: vị trí đã là thứ tự rung (engine.order, variant order, rung)
    # Prefer literal agreement within a folded group, including diacritics.
    literal = [unicodedata.normalize("NFC", c.text.strip()) for c in region_candidates]
    support = Counter(literal)

    def rank_key(i):
        c = region_candidates[i]
        engine = next(e for e in engines if e.name == c.engine)
        return (-len(members[group_of[i]]), -support[literal[i]], engine.order, i)
    consensus_id = candidates_out[min(range(n), key=rank_key)].rec_id if n else None
    has_text = any(c.text.strip() for c in region_candidates)
    if has_text:
        status, review, reasons = "recognized", False, ()
    elif region_candidates:
        status, review = "unreadable", True
        reasons = ("empty_text",) + tuple(f"engine_failed:{r}" for r in region_failed)
    else:
        status, review = "unreadable", True
        reasons = (("no_candidate",)
                   + tuple(f"engine_failed:{r}" for r in region_failed)
                   + tuple(f"empty_text:{r}" for r in region_empty))
    return (RegionSummary(region_key, status,
                          tuple(c.rec_id for c in candidates_out),
                          agreement_groups, consensus_id, review, tuple(reasons)),
            candidates_out)


def _replace_candidate(c: RecCandidate, vs_best, agreement_group) -> RecCandidate:
    """RecCandidate frozen — dựng lại với alignment/agreement đã tính."""
    from dataclasses import replace
    return replace(c,
                   alignment={"vs_best": vs_best, "method": ALIGNMENT_METHOD},
                   agreement_group=agreement_group)


def recognize_regions(preprocess_result, options: RecognitionOptions | None = None,
                      budget: RecognitionBudget | None = None,
                      cache: InferenceCache | None = None,
                      adapters: dict | None = None) -> RecognitionResult:
    """Recognition MỘT ảnh từ PreprocessingResult (Phase 06). KHÔNG fallback
    legacy ở đây (consumer quyết — spec §10).

    `adapters`: dict name → BaseRecAdapter inject (caller owns, stage không
    close). None ⇒ stage tự tạo từ options (primary + fallbacks) và close khi
    xong. Engine không khả dụng (available()=False) hoặc init lỗi ⇒ event +
    loại khỏi pool; pool rỗng ⇒ FAILED.
    """
    options = options or RecognitionOptions()
    budget = budget or RecognitionBudget()
    t0 = time.perf_counter()
    events: list[AeroEvent] = []
    info = getattr(preprocess_result, "provenance", {}) or {}
    image_sha = info.get("image_sha256", "")
    frame_id = int(info.get("frame_id", 0) or 0)
    report_up = getattr(preprocess_result, "report", None)
    upstream_state = getattr(report_up, "state", None) or "unknown"

    def result(state, regions=(), candidates=(), report=None):
        state_value = state.value if isinstance(state, ProcessingState) else state
        if report is None:
            # Early return (not_applicable/failed/no_buffer/no_engine) vẫn phải có
            # report — contract RecognitionResult.report không Optional. Report
            # zero-initialized: engines=(), không có inference nào chạy.
            limited = any(getattr(budget, f, None) is not None for f in
                          ("max_regions", "max_inference_calls",
                           "max_engine_calls_per_region",
                           "inference_time_budget_seconds"))
            report = RecExecutionReport(
                state=state_value, image_sha256=image_sha, frame_id=frame_id,
                policy=options.policy, engines=(),
                regions_total=len(regions),
                regions_recognized=sum(1 for r in regions if r.status == "recognized"),
                regions_unreadable=sum(1 for r in regions if r.status == "unreadable"),
                regions_no_buffer=sum(1 for r in regions if r.status == "no_buffer"),
                regions_budget_skipped=sum(1 for r in regions if r.status == "budget_skipped"),
                candidates=len(candidates), agreement_groups=0,
                budget=budget.to_dict(),
                budget_status=("within" if limited else "not_limited"),
                limiting_budgets=(), partial_reasons=(), init_seconds={},
                infer_seconds=round(time.perf_counter() - t0, 6),
                cache=cache.stats() if cache is not None else {})
        return RecognitionResult(state_value, image_sha, frame_id,
                                 tuple(candidates), tuple(regions), report, tuple(events))

    if upstream_state == "not_applicable":
        events.append(_ev(EventLevel.INFO, "recognition_not_applicable",
                          "preprocessing not_applicable — không nhận dạng được."))
        return result(ProcessingState.NOT_APPLICABLE)
    if upstream_state == "failed" or not getattr(preprocess_result, "variants", None):
        events.append(_ev(EventLevel.ERROR, "recognition_no_input",
                          f"preprocessing state='{upstream_state}' / không có variant "
                          "buffer — không nhận dạng được."))
        return result(ProcessingState.FAILED)
    if upstream_state == "partial":
        events.append(_ev(EventLevel.WARNING, "upstream_partial",
                          "preprocessing PARTIAL — một số region không có variant; "
                          "recognition chỉ chạy trên những gì có buffer."))

    grouped = _variants_by_region(preprocess_result)
    buffers = getattr(preprocess_result, "buffers", {}) or {}
    if not buffers:
        events.append(_ev(EventLevel.ERROR, "buffers_not_retained",
                          "PreprocessingResult không giữ buffer (retain_buffers=False) — "
                          "recognition cần pixel in-process."))
        return result(ProcessingState.FAILED,
                      regions=[RegionSummary(r, "no_buffer", review_required=True,
                                             reasons=("buffers_not_retained",))
                               for r in grouped])

    # --- engine pool -----------------------------------------------------------
    names = [options.primary_engine]
    for fb in options.fallback_engines:
        if fb not in names:
            names.append(fb)
    adapters = dict(adapters or {})
    own_adapters: list[BaseRecAdapter] = []
    engines: list[_Engine] = []
    for order, name in enumerate(names):
        try:
            injected = name in adapters
            adapter = adapters[name] if injected else create_recognizer(name)
            if not injected:
                own_adapters.append(adapter)
            probe = adapter.available()
            if not probe.get("available"):
                events.append(_ev(EventLevel.WARNING, f"engine_unavailable:{name}",
                                  f"engine '{name}' không khả dụng: {probe.get('reason')}",
                                  {"engine": name}))
                continue
            engine = _Engine(name, adapter, order)
            engine.init()
            engines.append(engine)
        except RecAdapterError as exc:
            events.append(_ev(EventLevel.ERROR, f"engine_init_failed:{name}",
                              f"engine '{name}' init lỗi: {exc.message}", exc.detail))
    if not engines:
        events.append(_ev(EventLevel.ERROR, "no_engine_available",
                          "không engine rec nào khả dụng — FAILED (fallback legacy "
                          "là quyết định consumer, spec §10)."))
        for adapter in own_adapters:
            try:
                adapter.close()
            except Exception:  # noqa: BLE001
                pass
        return result(ProcessingState.FAILED)
    if len(engines) < len(names):
        events.append(_ev(EventLevel.WARNING, "engine_pool_reduced",
                          f"pool giảm từ {len(names)} xuống {len(engines)} engine "
                          "(unavailable/init lỗi)."))
    engine_by_name = {e.name: e for e in engines}
    primary = engine_by_name.get(options.primary_engine, engines[0])

    # --- cache ------------------------------------------------------------------
    cache = cache if cache is not None else InferenceCache()

    def ladder_for(region_variants: list) -> list:
        """Danh sách rung (engine, variant) theo policy — chỉ variant có buffer.

        Deskew-first (C38): khi variant đầu (original) có nghiêng đo được
        (|orientation_deg| >= deskew_first_angle_deg) và tồn tại variant
        deskew/rectify có buffer, đặt variant rectified lên đầu ladder —
        escalation adaptive dừng ở rung đầu chấp nhận được, nên read yếu của
        original nghiêng sẽ chặn rung deskew nếu original đứng trước.
        """
        usable = [v for v in region_variants if v.variant_id in buffers]
        if not usable:
            return []
        if usable[0].operation == "original" \
                and options.deskew_first_angle_deg is not None:
            q0 = usable[0].quality
            if q0 is not None \
                    and abs(q0.orientation_deg) >= options.deskew_first_angle_deg:
                rect = next((v for v in usable[1:]
                             if v.operation in ("deskew", "rectify")), None)
                if rect is not None:
                    usable = [rect] + [v for v in usable if v is not rect]
        if usable[0].operation == "original" \
                and options.upscale_first_height_px is not None:
            q0 = usable[0].quality
            if q0 is not None and q0.scale_px < options.upscale_first_height_px:
                up = next((v for v in usable[1:]
                           if v.operation in ("upscale", "context",
                                              "context_thin", "context_light")), None)
                if up is not None:
                    usable = [up] + [v for v in usable if v is not up]
        first = usable[0]
        if options.policy == POLICY_PRIMARY_ONLY:
            return [(primary, first)]
        if options.policy == POLICY_BOUNDED_COMPARE:
            return [(e, first) for e in engines]
        rungs = [(primary, first)]
        rungs += [(primary, v) for v in usable[1:1 + options.variant_retry_limit]]
        rungs += [(e, first) for e in engines if e is not primary]
        return rungs

    def acceptable(raw: RawRecText) -> bool:
        """Rung nào dừng escalation (adaptive): text không rỗng và confidence
        không dưới ngưỡng retry (mặc định None = không bịa threshold)."""
        if not raw.text.strip():
            return False
        if (options.retry_below_confidence is not None
                and raw.confidence is not None
                and raw.confidence < options.retry_below_confidence):
            return False
        return True

    # --- chạy từng region ----------------------------------------------------------
    candidates: list[RecCandidate] = []
    summaries: list[RegionSummary] = []
    limiting: list[str] = []
    partial_reasons: list[str] = []
    engine_calls = 0
    infer_seconds = 0.0
    stop_global = False
    processed_regions = 0

    # --- language routing (policy operator 18/12: vi -> probe engine có dấu,
    # còn lại -> non-vi engine). Engine routing KHÔNG nằm trong ladder pool:
    # chỉ chạy MỘT lần mỗi region SAU consensus, và chỉ khi được inject qua
    # `adapters` (caller owns). Thiếu adapter ⇒ event + giữ consensus, không
    # đoán bừa. Mọi inference của routing tính chung engine_calls/budget.
    route_engines: dict = {}
    route_missing_noted: set = set()

    def route_engine(name: str):
        if name in route_engines:
            return route_engines[name]
        adapter = adapters.get(name)
        engine = None
        if adapter is not None:
            try:
                engine = _Engine(name, adapter, 900 + len(route_engines))
                engine.init()
            except RecAdapterError as exc:
                engine = None
                events.append(_ev(
                    EventLevel.ERROR,
                    f"route_engine_init_failed:{name}:{exc.code}",
                    f"engine routing '{name}' init lỗi: {exc.message}", exc.detail))
        route_engines[name] = engine
        return engine

    def route_run(engine, variant, region_key: str, word_image=None):
        """Một rung routing trên variant — cùng ngữ nghĩa cache/budget/empty như
        ladder (cache hit không tốn call; budget hard kiểm tra trước launch;
        text rỗng = không bằng chứng ⇒ None). Trả về (raw|None, status)."""
        nonlocal engine_calls, infer_seconds
        identity = _content_identity(variant)
        if word_image is not None:
            identity = f"word:{word_image.shape}:{hashlib.sha256(word_image).hexdigest()}"
        key = rec_cache_key(image_sha, frame_id, identity,
                            engine.engine_key, engine.config_hash, engine.device)
        raw = cache.get(key)
        if raw is None:
            if (budget.max_inference_calls is not None
                    and engine_calls + 1 > budget.max_inference_calls):
                return None, "budget_exhausted"
            t1 = time.perf_counter()
            try:
                engine_calls += 1
                res = engine.adapter.recognize(
                    RecInput(key=variant.variant_id if word_image is None else identity,
                             array=buffers[variant.variant_id] if word_image is None else word_image))
                raw = RawRecText(text=res.text, confidence=res.confidence,
                                 input_size=res.input_size, seconds=res.seconds,
                                 warnings=res.warnings)
                cache.put(key, raw)
            except RecAdapterError as exc:
                events.append(_ev(
                    EventLevel.ERROR,
                    f"route_inference_failed:{engine.name}:{exc.code}",
                    f"engine routing '{engine.name}' lỗi trên "
                    f"'{variant.variant_id}': {exc.message}",
                    {**exc.detail, "region": region_key}))
                return None, "error"
            finally:
                infer_seconds += time.perf_counter() - t1
        if not raw.text.strip():
            return None, "empty"
        return raw, "ok"

    def _missing_route_event(kind: str, name: str):
        if kind not in route_missing_noted:
            route_missing_noted.add(kind)
            events.append(_ev(
                EventLevel.WARNING, "language_routing_unavailable",
                f"engine routing '{name}' không được inject — language routing "
                "bỏ qua các region thuộc nhánh này; consensus giữ nguyên.",
                {"engine": name}))

    for region_key, region_variants in grouped.items():
        if not region_variants:
            # không xảy ra từ _variants_by_region (group sinh ra từ variant) —
            # giữ nhánh phòng thủ, không bịa status
            summaries.append(RegionSummary(region_key, "no_variants",
                                           review_required=True,
                                           reasons=("no_variants",)))
            continue
        if stop_global:
            limiting.append("max_inference_calls")
            summaries.append(RegionSummary(region_key, "budget_skipped",
                                           reasons=("max_inference_calls",)))
            continue
        if budget.max_regions is not None and processed_regions >= budget.max_regions:
            limiting.append("max_regions")
            partial_reasons.append("budget:max_regions")
            events.append(_ev(EventLevel.WARNING, "budget_regions_exhausted",
                              f"max_regions={budget.max_regions} reached — region "
                              f"'{region_key}' trở đi không nhận dạng (hard budget)."))
            summaries.append(RegionSummary(region_key, "budget_skipped",
                                           reasons=("max_regions",)))
            continue

        rungs = ladder_for(region_variants)
        if not rungs:
            summaries.append(RegionSummary(region_key, "no_buffer", review_required=True,
                                           reasons=("variant_buffers_missing",)))
            partial_reasons.append(f"no_buffer:{region_key}")
            processed_regions += 1
            continue

        per_region_cap = budget.max_engine_calls_per_region
        if per_region_cap is not None and len(rungs) > per_region_cap:
            limiting.append("max_engine_calls_per_region")
            events.append(_ev(EventLevel.WARNING, "budget_region_calls_truncated",
                              f"region '{region_key}': ladder {len(rungs)} rung > "
                              f"max_engine_calls_per_region={per_region_cap} — cắt "
                              "hard, ghi tường minh.", {"region": region_key}))
            rungs = rungs[:per_region_cap]

        region_candidates: list[RecCandidate] = []
        region_failed: list[str] = []
        region_empty: list[str] = []
        stop_before = stop_global
        for rung_index, (engine, variant) in enumerate(rungs):
            key = rec_cache_key(image_sha, frame_id, _content_identity(variant),
                                engine.engine_key, engine.config_hash, engine.device)
            raw = cache.get(key)
            from_cache = raw is not None
            if not from_cache:
                if (budget.max_inference_calls is not None
                        and engine_calls + 1 > budget.max_inference_calls):
                    stop_global = True
                    limiting.append("max_inference_calls")
                    partial_reasons.append("budget:max_inference_calls")
                    events.append(_ev(EventLevel.WARNING, "budget_calls_exhausted",
                                      f"max_inference_calls={budget.max_inference_calls} "
                                      "— dừng trước khi launch (hard budget)."))
                    break
                t1 = time.perf_counter()
                try:
                    engine_calls += 1
                    res = engine.adapter.recognize(
                        RecInput(key=variant.variant_id,
                                 array=buffers[variant.variant_id]))
                    raw = RawRecText(text=res.text, confidence=res.confidence,
                                     input_size=res.input_size, seconds=res.seconds,
                                     warnings=res.warnings)
                    cache.put(key, raw)
                except RecAdapterError as exc:
                    region_failed.append(f"{engine.name}:{variant.variant_id}")
                    partial_reasons.append(
                        f"engine_error:{engine.name}:{variant.variant_id}")
                    events.append(_ev(
                        EventLevel.ERROR,
                        f"inference_failed:{engine.name}:{exc.code}",
                        f"engine '{engine.name}' lỗi trên '{variant.variant_id}': "
                        f"{exc.message}",
                        {**exc.detail, "region": region_key}))
                    continue
                finally:
                    infer_seconds += time.perf_counter() - t1
            else:
                infer_seconds += raw.seconds
            if not raw.text.strip():
                # Engine trả text rỗng = không có bằng chứng text — KHÔNG tạo
                # candidate (không bịa), ghi event + reason, ladder tiếp tục.
                region_empty.append(f"{engine.name}:{variant.variant_id}")
                partial_reasons.append(f"empty_text:{engine.name}:{variant.variant_id}")
                events.append(_ev(
                    EventLevel.WARNING, f"empty_recognition:{engine.name}",
                    f"engine '{engine.name}' trả text rỗng trên "
                    f"'{variant.variant_id}' — không tạo candidate; rung kế tiếp.",
                    {"region": region_key, "from_cache": from_cache}))
                continue
            rec_id = sha256_json({
                "image": image_sha, "frame": frame_id, "region": region_key,
                "variant": variant.variant_id, "engine": engine.engine_key,
                "rung": rung_index,
            })[:24]
            region_candidates.append(RecCandidate(
                rec_id=rec_id, region=region_key, engine=engine.name,
                model_card_version=engine.card.to_dict(), text=raw.text,
                confidence_raw=raw.confidence, confidence_calibrated=None,
                alignment={"vs_best": None, "method": ALIGNMENT_METHOD},
                agreement_group=None, variant_ref=variant.variant_id,
                language_hint=options.language_hint, from_cache=from_cache,
                seconds=raw.seconds, warnings=raw.warnings))
            if options.policy == POLICY_ADAPTIVE and acceptable(raw):
                if options.corroborate_letters and engine is primary:
                    first_text = region_candidates[0].text.strip()
                    if (sum(ch.isalpha() for ch in first_text) >= 3
                            and not any(ch.isdigit() for ch in first_text)):
                        votes = Counter(unicodedata.normalize("NFC", c.text.strip())
                                        for c in region_candidates)
                        if max(votes.values()) < 2:
                            continue
                break   # rung chấp nhận được — không chạy engine bổ sung
        if stop_global and not stop_before and not region_candidates:
            # budget cắt TRƯỚC khi region này có bằng chứng nào — không tính
            # là unreadable (engine chưa kịp chạy cho region này)
            summaries.append(RegionSummary(region_key, "budget_skipped",
                                           reasons=("max_inference_calls",)))
            continue
        summary, grouped = summarize_region(region_key, region_candidates, region_failed,
                                            engines, options.agreement_threshold,
                                            tuple(region_empty))
        if options.corroborate_letters:
            supported = _letter_consensus(grouped)
            choice = supported or summary.consensus_id
            # A new consensus must not silently remove a previously publishable row.
            eligible = [c.rec_id for c in grouped if c.confidence_raw is None
                        or c.confidence_raw >= options.output_minimum]
            if eligible and choice not in eligible:
                choice = eligible[0] if eligible[0] == grouped[0].rec_id else summary.consensus_id
            if choice != summary.consensus_id:
                summary = replace(summary, consensus_id=choice)
        # --- language routing: probe bằng text CÓ dấu; "vie" => text của probe,
        # còn lại => text của non-vi engine. Consensus cũ KHÔNG bị xoá: vẫn nằm
        # trong candidates, và RegionSummary.routed_from cho controller đưa text
        # cũ vào alternatives của row (evidence preserved).
        if (options.search_text_only and grouped
                and not any(ch.isalpha() for c in grouped for ch in c.text)):
            # Keep the original crop reference, without a second OCR pass.
            summary = replace(summary, reasons=summary.reasons + ("deferred_non_text",))
        elif (options.lean and options.language_routing and summary.consensus_id
                and not stop_global):
            # One independent reading, then a tie-breaker only for disputed
            # words. Numeric conflicts are checked against pixels by verify.
            first = next(c for c in grouped if c.rec_id == summary.consensus_id)
            var = next(v for v in region_variants if v.variant_id == first.variant_ref)
            letters = sum(ch.isalpha() for ch in first.text) >= 2 and not _digits(first.text)
            routes = ([options.routing_probe_engine, options.routing_nonvi_engine]
                      if letters else [options.routing_nonvi_engine])
            used = {c.engine for c in grouped}
            calls = rung_index + 1
            for name in routes:
                if name in used:
                    continue
                if calls >= 3 or (per_region_cap is not None and calls >= per_region_cap):
                    break
                engine = engine_by_name.get(name) or route_engine(name)
                if engine is None:
                    continue
                used.add(name)
                calls += 1
                image = None
                if first.text.strip().isdecimal() and name == "tesseract_rec":
                    from core.aero.imaging.preprocessing import focused_view
                    # Preserve orientation corrections for vertical dimensions.
                    source = buffers[var.variant_id]
                    focused = (focused_view(source, True)
                               if var.operation == "original" and source.shape[0] < 24
                               and source.shape[1] > source.shape[0]
                               else None)
                    if focused is not None:
                        image = focused[-1]
                raw, status = route_run(engine, var, region_key, image)
                if raw is None:
                    continue
                rid = sha256_json({"image": image_sha, "frame": frame_id,
                                   "variant": var.variant_id, "engine": engine.engine_key,
                                   "region": region_key, "rung": "lean"})[:24]
                extra = RecCandidate(
                    rec_id=rid, region=region_key, engine=name,
                    model_card_version=engine.card.to_dict(), text=raw.text,
                    confidence_raw=raw.confidence, confidence_calibrated=None,
                    alignment={"vs_best": None, "method": ALIGNMENT_METHOD},
                    agreement_group=None, variant_ref=var.variant_id,
                    language_hint=detect_language(raw.text), seconds=raw.seconds,
                    warnings=raw.warnings)
                grouped = [*grouped, extra]
                summary = replace(summary, candidate_ids=tuple(c.rec_id for c in grouped))
                if unicodedata.normalize("NFC", raw.text.strip()) == unicodedata.normalize("NFC", first.text.strip()):
                    break
        elif (options.language_routing and summary.status == "recognized"
                and summary.consensus_id is not None and not stop_global):
            cons = next((c for c in grouped if c.rec_id == summary.consensus_id), None)
            probe = route_engine(options.routing_probe_engine)
            if cons is None:
                pass
            elif probe is None:
                _missing_route_event("probe", options.routing_probe_engine)
            else:
                var = next((v for v in region_variants
                            if v.variant_id == cons.variant_ref), region_variants[0])
                praw, pr_status = route_run(probe, var, region_key)
                if (options.corroborate_letters and per_region_cap is None and not _digits(cons.text)
                        and (praw is None or praw.confidence is None
                             or praw.confidence < options.output_minimum)):
                    reads = []
                    for extra in region_variants:
                        if (extra.operation not in ("context", "context_thin", "context_light")
                                or extra.variant_id not in buffers):
                            continue
                        reread, status = route_run(probe, extra, region_key)
                        if status == "budget_exhausted":
                            break
                        if reread and not _digits(reread.text) and detect_language(reread.text) == "vie":
                            reads.append((reread, extra))
                    if reads:
                        votes = Counter(fold(r.text) for r, _ in reads)
                        if praw:
                            votes[fold(praw.text)] += 1
                        best, variant = max(reads, key=lambda item: (
                            votes[fold(item[0].text)], item[0].confidence or 0))
                        agrees = votes[fold(best.text)] >= 2
                        initial_score = (praw.confidence or 0) if praw else 0
                        if agrees and (best.confidence or 0) > initial_score:
                            praw, var, pr_status = best, variant, "ok"
                            events.append(_ev(EventLevel.INFO, "context_reread_selected",
                                              "Corroborated small text from padded crop.",
                                              {"region": region_key, "operation": var.operation}))
                lang = detect_language(praw.text) if praw is not None else None
                if (lang == "vie" and options.corroborate_letters and per_region_cap is None
                        and probe.name == "vietocr_rec" and not _digits(cons.text)
                        and (praw.confidence or 0) >= options.output_minimum):
                    original = next((buffers.get(v.variant_id) for v in region_variants
                                     if v.operation == "original"), None)
                    words = praw.text.split()
                    for index, views in _word_views(original, praw.text, cons.text):
                        checks = [route_run(probe, var, region_key, view)[0] for view in views]
                        if not all(c and (c.confidence or 0) >= .7 for c in checks):
                            continue
                        reading = checks[0].text.strip()
                        if (reading == checks[1].text.strip() and reading != words[index]
                                and _tone_base(reading) == _tone_base(words[index])
                                and reading != _tone_base(reading)):
                            words[index] = reading
                            events.append(_ev(EventLevel.INFO, "word_tone_reread",
                                              "Two isolated crops agree on tone.",
                                              {"region": region_key, "word": index}))
                    if " ".join(words) != praw.text and " ".join(praw.text.split()) == praw.text:
                        praw = replace(praw, text=" ".join(words),
                                       warnings=tuple(praw.warnings) + ("word_tone_reread",))
                r_engine, r_raw, route_status = probe, praw, pr_status
                if lang != "vie":
                    nonvi = route_engine(options.routing_nonvi_engine)
                    if nonvi is None:
                        _missing_route_event("nonvi", options.routing_nonvi_engine)
                        r_engine, r_raw = None, None
                    else:
                        r_raw2, st2 = route_run(nonvi, var, region_key)
                        route_status = st2
                        if r_raw2 is not None:
                            r_engine, r_raw = nonvi, r_raw2
                        elif r_raw is None:
                            r_engine = None
                route_demoted = False
                if r_raw is not None and options.corroborate_letters \
                        and _digits(r_raw.text) != _digits(cons.text):
                    # C41 digit-safe: chữ số là vùng không mơ hồ của ảnh
                    # scan/CAD; probe sai số ⇒ loại candidate routed dưới
                    # minimum ĐỂ BẢO VỆ digit (không đổi — first-pass tin hơn).
                    route_status = "digit_mismatch"
                    r_raw = None
                elif r_raw is not None and options.corroborate_letters \
                        and r_raw.confidence is not None \
                        and r_raw.confidence < options.output_minimum \
                        and (cons.confidence_raw is None
                             or cons.confidence_raw >= options.output_minimum):
                    # R5: ứng viên routed dưới output_minimum KHÔNG bị vứt bỏ
                    # trước phân xử — giữ làm candidate (kèm cờ, KHÔNG thành
                    # consensus để RowMapper không mất row khi phát hành);
                    # Decision Engine vẫn xét ứng viên này như mọi ứng viên.
                    route_status = "below_output_minimum"
                    route_demoted = True
                    r_raw = replace(r_raw, warnings=tuple(r_raw.warnings)
                                    + ("below_output_minimum_kept",))
                if r_raw is not None:
                    rid = sha256_json({
                        "image": image_sha, "frame": frame_id, "region": region_key,
                        "variant": var.variant_id, "engine": r_engine.engine_key,
                        "rung": "route",
                    })[:24]
                    routed = RecCandidate(
                        rec_id=rid, region=region_key, engine=r_engine.name,
                        model_card_version=r_engine.card.to_dict(), text=r_raw.text,
                        confidence_raw=r_raw.confidence, confidence_calibrated=None,
                        alignment={"vs_best": None, "method": ALIGNMENT_METHOD},
                        agreement_group=None, variant_ref=var.variant_id,
                        language_hint=lang, seconds=r_raw.seconds,
                        warnings=r_raw.warnings)
                    grouped = list(grouped) + [routed]
                    reasons = ("language_routing",)
                    digit_mismatch = _digits(r_raw.text) != _digits(cons.text)
                    if digit_mismatch:
                        reasons += ("digit_mismatch_routed_firstpass",)
                        events.append(_ev(
                            EventLevel.WARNING, "language_routing_digit_mismatch",
                            f"region '{region_key}': chữ số của text routed "
                            f"('{r_raw.text[:40]}') khác first-pass "
                            f"('{cons.text[:40]}') — ghi cờ, verification stage "
                            "quyết định trạng thái cuối.",
                            {"region": region_key, "routed": r_raw.text,
                             "first_pass": cons.text}))
                    if _fold_nospace(r_raw.text) != _fold_nospace(cons.text):
                        # Khác cấp TỪ (không chỉ dấu): skeleton lệch ⇒ có thể
                        # thay từ sai (vd RAY→TRAY). Ghi cờ tường minh; text
                        # first-pass vẫn bảo toàn trong alternatives (D13).
                        reasons += ("word_mismatch_routed_firstpass",)
                        events.append(_ev(
                            EventLevel.WARNING, "language_routing_word_mismatch",
                            f"region '{region_key}': text routed khác first-pass "
                            f"ở cấp từ/skeleton ('{cons.text[:40]}' → "
                            f"'{r_raw.text[:40]}') — ghi cờ; verification stage "
                            "quyết định trạng thái cuối.",
                            {"region": region_key, "routed": r_raw.text,
                             "first_pass": cons.text}))
                    if digit_mismatch or route_demoted:
                        # C41 digit-safe: chữ số là vùng không mơ hồ của ảnh
                        # scan/CAD; probe sai số ⇒ first-pass đáng tin hơn.
                        # R5: routed dưới output_minimum ⇒ giữ first-pass làm
                        # consensus; routed chỉ còn candidate + cờ guard,
                        # KHÔNG phát hành text probe (RowMapper sẽ lọc khi
                        # xuất — nhưng ứng viên vẫn qua Decision Engine).
                        summary = replace(summary,
                                           reasons=summary.reasons + reasons)
                        if route_demoted:
                            summary = replace(
                                summary, reasons=summary.reasons
                                + ("below_output_minimum_routed_not_consensus",))
                            events.append(_ev(
                                EventLevel.WARNING,
                                "language_routing_below_output_minimum",
                                f"region '{region_key}': routed confidence "
                                f"<'{options.output_minimum}' — giữ làm "
                                f"candidate (không thành consensus); qua "
                                f"Decision Engine + cổng phát hành legacy.",
                                {"region": region_key,
                                 "routed": r_raw.text[:40],
                                 "confidence": r_raw.confidence}))
                    else:
                        summary = replace(summary, consensus_id=rid,
                                          routed_from=tuple([str(summary.consensus_id)]),
                                          reasons=summary.reasons + reasons)
                        events.append(_ev(
                            EventLevel.INFO, "language_routed",
                            f"region '{region_key}': lang={lang or 'None'} → engine "
                            f"'{r_engine.name}' thành consensus; first-pass "
                            f"'{cons.engine}' giữ trong candidates + alternatives.",
                            {"region": region_key, "lang": lang,
                             "engine": r_engine.name,
                             "first_pass_rec_id": cons.rec_id}))
                elif route_status not in ("budget_exhausted",):
                    events.append(_ev(
                        EventLevel.WARNING, "language_routing_skipped",
                        f"region '{region_key}': routing không cho bằng chứng "
                        f"(status={route_status}) — giữ consensus.",
                        {"region": region_key, "status": route_status}))
        candidates.extend(grouped)
        processed_regions += 1
        summaries.append(summary)

    # --- advisory time budget (ghi, không cắt) ------------------------------------
    if (budget.inference_time_budget_seconds is not None
            and infer_seconds > budget.inference_time_budget_seconds):
        limiting.append("inference_time_budget_seconds")
        events.append(_ev(EventLevel.WARNING, "budget_time_exceeded",
                          f"infer {infer_seconds:.3f}s > ngân sách advisory "
                          f"{budget.inference_time_budget_seconds}s (ghi, không cắt)."))

    # --- state -----------------------------------------------------------------------
    bad = [s for s in summaries if s.status in ("unreadable", "no_buffer", "budget_skipped")]
    if bad or stop_global:
        state = ProcessingState.PARTIAL
    elif not summaries:
        state = ProcessingState.FAILED
    else:
        state = ProcessingState.SUCCESS

    budget_limited = any(getattr(budget, f, None) is not None for f in
                         ("max_regions", "max_inference_calls",
                          "max_engine_calls_per_region",
                          "inference_time_budget_seconds"))
    report = RecExecutionReport(
        state=state.value, image_sha256=image_sha, frame_id=frame_id,
        policy=options.policy, engines=tuple(e.card.to_dict() for e in engines),
        regions_total=len(summaries),
        regions_recognized=sum(1 for s in summaries if s.status == "recognized"),
        regions_unreadable=sum(1 for s in summaries if s.status == "unreadable"),
        regions_no_buffer=sum(1 for s in summaries if s.status == "no_buffer"),
        regions_budget_skipped=sum(1 for s in summaries if s.status == "budget_skipped"),
        candidates=len(candidates),
        agreement_groups=sum(1 for s in summaries
                             for g in s.agreement_groups.values() if len(g) >= 2),
        budget=budget.to_dict(),
        budget_status=("exhausted" if stop_global else
                       ("within" if budget_limited else "not_limited")),
        limiting_budgets=tuple(dict.fromkeys(limiting)),
        partial_reasons=tuple(dict.fromkeys(partial_reasons)),
        init_seconds={e.name: e.init_seconds for e in engines},
        infer_seconds=infer_seconds, cache=cache.stats())
    events.append(_ev(EventLevel.INFO, "recognition_complete",
                      f"state={state.value} regions={len(summaries)} "
                      f"recognized={report.regions_recognized} "
                      f"candidates={len(candidates)} cache_hits={cache.hits} "
                      f"engine_calls={engine_calls}",
                      {"seconds": round(time.perf_counter() - t0, 4),
                       "engine_calls": engine_calls, "lean": options.lean,
                       "recognition_version": "aero-recognition-07",
                       "cache": cache.stats()}))
    for adapter in own_adapters:
        try:
            adapter.close()
        except Exception:  # noqa: BLE001 — cleanup không fail pipeline
            pass
    return result(state, regions=summaries, candidates=candidates, report=report)
