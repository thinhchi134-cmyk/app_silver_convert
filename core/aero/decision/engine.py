"""Final Decision Engine (AERO V3 — master prompt §5/§8/§10).

Stage phân xử CUỐI cùng, chạy sau recognition (Phase 07) → verification
(Phase 08) → recovery (Phase 09), trước layout: gom MỌI ứng viên của một
vùng chữ (không chỉ consensus), phân loại nội dung (numeric / vietnamese /
english / technical / mixed), phân xử xung đột theo loại và chọn MỘT kết
quả có bằng chứng — hoặc ghi conflict/unresolved để review.

Luồng quyết định (master prompt §6/§8/§10 + V3.1 R1-R6):
0. Gom các region chồng lấn bbox + cùng text thành MỘT vùng chữ thực tế
   (grouping.py) — một phân xử, một row cho cả cluster; chữ giống nhau ở
   vị trí khác KHÔNG gộp.
1. Có ứng viên verified (re-read bằng engine khác, Phase 08) duy nhất
   ⇒ chọn, state=verified (bằng chứng ảnh là mạnh nhất).
2. Nhiều ứng viên verified mâu thuẫn ⇒ conflict (không đánh dấu cả hai).
3. Một nhóm text duy nhất ⇒ accepted CHỈ khi ≥ min_distinct_engines engine
   độc lập cùng đọc một phía; một lượt đọc đơn lẻ không re-read ⇒
   unresolved (R4: số lượng ứng viên không phải bằng chứng).
4. Nhiều nhóm ⇒ arbiter theo phân loại (numeric/text/technical/mixed):
   - khác biệt cấu trúc (độ dài, dấu, protected value, khác từ) chỉ giải
     được bằng verified re-read;
   - khác biệt confusable/dấu chỉ giải được khi ≥ min_distinct_engines
     engine độc lập cùng đọc một phía;
   - nhiều nhóm đủ bằng chứng ⇒ xếp hạng bằng final_score (scoring.py);
     thua điểm tuyệt đối (tie) ⇒ conflict — KHÔNG lấy "confidence lớn nhất".
5. Không đủ bằng chứng ⇒ unresolved (giữ nguyên mọi ứng viên, không xóa).
6. Ứng viên recovery (Phase 09) đi qua ĐÚNG engine này (R5) — không được
   tính là engine độc lập và không tự phát hành row.

Bất biến: text NGUYÊN VĂN từ Phase 07 (chỉ lựa chọn, không sửa/không sinh
text mới); deterministic (không RNG/thời gian trong contract); input bất biến.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, replace

from core.aero.decision import crossregion, grouping, numeric, technical
from core.aero.decision import text as text_mod
from core.aero.decision.alignment import char_diff, has_vietnamese_marks, word_diff
from core.aero.decision.numeric import numeric_like
from core.aero.decision.scoring import (
    DecisionWeights,
    final_score,
)
from core.aero.quality.verify_gates import protected_spans
from core.aero.quality.verification import EVIDENCE_REREAD
from core.aero.recognizers.textutil import skeleton_distance
from core.aero.types import AeroEvent, EventLevel

DECISION_VERSION = "aero-decision-v3"
STAGE = "decision"

CLASS_NUMERIC = "numeric"
CLASS_VIETNAMESE = "vietnamese_text"
CLASS_ENGLISH = "english_text"
CLASS_TECHNICAL = "technical_code"
CLASS_MIXED = "mixed"
CLASSIFICATIONS = (CLASS_NUMERIC, CLASS_VIETNAMESE, CLASS_ENGLISH,
                   CLASS_TECHNICAL, CLASS_MIXED)

STATE_VERIFIED = "verified"
STATE_ACCEPTED = "accepted"
STATE_SEARCHABLE = "searchable"
STATE_CONFLICT = "conflict"
STATE_UNRESOLVED = "unresolved"

# Confidence gốc của từng engine (dùng để HIỆU CHỈNH khi đánh giá chất lượng —
# không bao giờ là điều kiện quyết định duy nhất, master prompt §2/§6).
ENGINE_CONF_BASE = {"vietocr_rec": 0.80, "tesseract_rec": 0.75,
                    "paddle_rec": 0.85}


def fold_for_match(text: str) -> str:
    """Chuẩn hóa CHỈ để so sánh ứng viên (không dùng phát hành): NFD bỏ dấu
    thanh, lowercase, bỏ ký tự ngoài chữ/số/khoảng trắng, gộp khoảng trắng.
    'RAY NHÔM TRÊN' và '-RAY NHOM TREN' cho cùng fold — hai literal khác nhau
    vẫn giữ NGUYÊN VĂN khi chọn phát hành."""
    nfd = unicodedata.normalize("NFD", text or "")
    stripped = "".join(c for c in nfd if not unicodedata.combining(c))
    cleaned = re.sub(r"[^\w\s]", " ", stripped.casefold(), flags=re.UNICODE)
    return " ".join(cleaned.split())


def calibrated_confidence(conf, engine) -> float | None:
    """Confidence chia theo mức gốc của engine (clamp [0,1]) — confidence thô
    của tesseract không so trực tiếp với paddle được."""
    if conf is None:
        return None
    base = ENGINE_CONF_BASE.get(str(engine or ""), 0.8)
    return max(0.0, min(1.0, float(conf) / base))

LIMITATIONS = (
    "Trọng số scoring là khởi tạo thử nghiệm (master prompt §10) — KHÔNG phải "
    "xác suất đã hiệu chuẩn; calibration blocked bởi A3 (chưa có GT).",
    "confidence_calibrated=None ⇒ term calibrated_confidence luôn bị loại "
    "khỏi final_score (trọng số chuẩn hóa trên term có bằng chứng).",
    "cross_region_support chỉ là bằng chứng ngữ cảnh (contextual_consistency) "
    "— không sao chép text giữa vùng, không hợp nhất tọa độ vùng độc lập.",
    "Arbiter không sửa text và không dùng từ điển cố định; selection chỉ lấy "
    "từ ứng viên Phase 07/09 có sẵn.",
    "Cross-region chưa so sánh thị giác (SSIM/embedding) ở V3 — chỉ fold text "
    "+ hình học bbox; limitation đã tài liệu hóa.",
)

# Mã kỹ thuật đặc trưng ngoài protected spans (master prompt §8.3).
_TECH_RE = re.compile(
    r"(?:[A-ZØĐ]{1,4}\d[\d.,]*\s*[-–—x×/]\s*\d)"     # D12.01-300x600
    r"|[Ø⌀]\s?\d"                                      # Ø16
    r"|\b\d+[a-zA-Z]\d{2,3}\b"                         # 16a200
    r"|[+-]\d+[.,]\d{2,3}\b"                           # +48.700 (cao độ)
    r"|\b[A-Z]{1,3}\s?\d+/\d+\b"                       # TL 1/25 (tỷ lệ)
)


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def classify_region(text: str) -> str:
    """Phân loại nội dung một vùng theo text ứng viên (evidence-based,
    không từ điển). Thứ tự: technical span/regex → numeric → vietnamese →
    english → mixed. Phân loại KHÔNG phải quyết định — chỉ chọn arbiter."""
    stripped = (text or "").strip()
    if not stripped:
        return CLASS_MIXED
    kinds = {s["kind"] for s in protected_spans(stripped)}
    if kinds & {"dimension", "identifier", "formula", "symbol"}:
        return CLASS_TECHNICAL
    if _TECH_RE.search(stripped):
        return CLASS_TECHNICAL
    if numeric_like(stripped):
        return CLASS_NUMERIC
    letters = sum(1 for c in stripped if c.isalpha())
    digits = sum(1 for c in stripped if c.isdigit())
    if has_vietnamese_marks(stripped):
        return CLASS_VIETNAMESE
    if letters and digits:
        return CLASS_MIXED
    if letters:
        return CLASS_ENGLISH
    return CLASS_MIXED


@dataclass(frozen=True)
class DecisionOptions:
    """Cấu hình decision engine — nhỏ nhất có thể, mặc định an toàn."""

    enable_cross_region: bool = True
    min_distinct_engines: int = 2
    technical_require_stability: bool = True
    enable_grouping: bool = True
    weights: DecisionWeights | None = None
    lean: bool = False
    search_text_only: bool = False

    def to_dict(self) -> dict:
        return {"search_text_only": self.search_text_only, "lean": self.lean, "enable_cross_region": self.enable_cross_region,
                "min_distinct_engines": self.min_distinct_engines,
                "technical_require_stability": self.technical_require_stability,
                "enable_grouping": self.enable_grouping,
                "weights": (self.weights or DecisionWeights()).as_dict(),
                "decision_version": DECISION_VERSION}


@dataclass(frozen=True)
class GroupInfo:
    """Một nhóm ứng viên TEXT GIỐNG NHAU (literal) trong một region."""

    index: int
    text: str
    rec_ids: tuple                 # tuple[str] — thứ tự ứng viên gốc
    engines: frozenset             # engine độc lập trong nhóm
    variant_refs: frozenset        # variant preprocessing đã đọc ra text này
    verified: bool                 # có ứng viên trong nhóm được Phase 08 verified
    unresolved: bool               # có ứng viên trong nhóm bị Phase 08 unresolved
    support: float | None = None   # cross-region contextual support (§9)

    def to_dict(self) -> dict:
        return {"index": self.index, "text": self.text,
                "rec_ids": list(self.rec_ids),
                "engines": sorted(self.engines),
                "variant_refs": sorted(self.variant_refs),
                "verified": self.verified, "unresolved": self.unresolved,
                "support": self.support}


@dataclass(frozen=True)
class RegionDecision:
    """Phán quyết cho MỘT region."""

    region: str
    classification: str
    state: str                     # verified | accepted | conflict | unresolved
    selected_rec_id: str | None
    selected_text: str | None
    reason: str
    score: dict | None = None      # {"final": float|None, "used": {}, "missing": []}
    candidates: tuple = ()         # tuple[dict] mọi ứng viên vùng (rec_id/engine/text)
    groups: tuple = ()             # tuple[GroupInfo]
    notes: tuple = ()
    disputed: tuple = ()           # tuple[dict] — text đối thủ + vị trí ký tự
                                   # tranh chấp (R3: con trỏ re-read)

    def to_dict(self) -> dict:
        return {"region": self.region, "classification": self.classification,
                "state": self.state, "selected_rec_id": self.selected_rec_id,
                "selected_text": self.selected_text, "reason": self.reason,
                "score": self.score,
                "candidates": [dict(c) for c in self.candidates],
                "groups": [g.to_dict() for g in self.groups],
                "notes": list(self.notes),
                "disputed": [dict(d) for d in self.disputed]}


@dataclass(frozen=True)
class DecisionResult:
    """Trả về của decision stage cho MỘT ảnh (mirror RecognitionResult)."""

    state: str                     # success | not_applicable
    image_sha256: str
    frame_id: int
    decisions: tuple               # tuple[RegionDecision]
    unresolved: tuple              # tuple[dict] — vùng chưa đủ bằng chứng (§14.4)
    report: dict
    events: tuple = ()

    def to_dict(self) -> dict:
        return {"decision_version": DECISION_VERSION,
                "state": self.state, "image_sha256": self.image_sha256,
                "frame_id": self.frame_id,
                "decisions": [d.to_dict() for d in self.decisions],
                "unresolved": [dict(u) for u in self.unresolved],
                "report": self.report,
                "events": [e.to_dict() for e in self.events]}

    def to_json(self, **kwargs) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


def _ev(level: EventLevel, code: str, message: str, detail=None) -> AeroEvent:
    return AeroEvent(STAGE, level, code, message, detail)


def _candidate_view(c) -> dict:
    return {"rec_id": str(_get(c, "rec_id", "") or ""),
            "region": str(_get(c, "region", "") or ""),
            "engine": str(_get(c, "engine", "") or ""),
            "text": str(_get(c, "text", "") or ""),
            "agreement_group": _get(c, "agreement_group"),
            "variant_ref": str(_get(c, "variant_ref", "") or ""),
            "confidence": _get(c, "confidence_raw"),
            "source": str(_get(c, "source", "") or "")}


def _verification_view(verified):
    views = {}
    if verified is None:
        return views
    for v in (_get(verified, "verifications", ()) or ()):
        rid = str(_get(v, "rec_id", "") or "")
        if rid:
            views[rid] = str(_get(v, "status", "") or "")
    return views


def _reread_ids(verified) -> set:
    """rec_id có bằng chứng re-read (EVIDENCE_REREAD) trong verification
    (R3 — conflict/unresolved phải ghi nhận đã thử re-read hay chưa)."""
    ids = set()
    if verified is None:
        return ids
    for v in (_get(verified, "verifications", ()) or ()):
        rid = str(_get(v, "rec_id", "") or "")
        if not rid:
            continue
        if "focused_reread_attempted" in (_get(v, "flags", ()) or ()):
            ids.add(rid)
        for e in (_get(v, "evidence", ()) or ()):
            if str(_get(e, "kind", "") or "") == EVIDENCE_REREAD:
                ids.add(rid)
                break
    return ids


def _representative(groups):
    """Nhóm đại diện: support (số ứng viên) nhiều nhất, rồi engine nhiều nhất,
    rồi index nhỏ nhất — deterministic."""
    return min(groups, key=lambda g: (-len(g.rec_ids), -len(g.engines), g.index))


def _score_group(g: GroupInfo, all_groups, region_engines: int,
                 region_variants: int, bbox, weights) -> dict:
    """Term bằng chứng cho một nhóm (master prompt §10). Term không xác định
    ⇒ None — scoring tự loại và chuẩn hóa trọng số, không bịa giá trị."""
    terms = {}
    if g.verified:
        terms["visual_evidence"] = 1.0
    elif g.unresolved:
        terms["visual_evidence"] = 0.0
    else:
        terms["visual_evidence"] = None
    terms["independent_engine_agreement"] = (
        len(g.engines) / region_engines if region_engines >= 2 else None)
    # R4: các variant preprocessing của CÙNG một ảnh KHÔNG phải bằng chứng độc
    # lập — term stability luôn bị loại (không đếm variant như engine).
    terms["preprocessing_stability"] = None
    others = [o for o in all_groups if o.index != g.index]
    if others:
        nearest = min(others,
                      key=lambda o: (skeleton_distance(g.text, o.text), o.index))
        span = max(len(g.text), len(nearest.text), 1)
        terms["character_alignment"] = max(
            0.0, 1.0 - skeleton_distance(g.text, nearest.text) / span)
    else:
        terms["character_alignment"] = None
    if bbox and len(bbox) == 4:
        try:
            valid = (math.isfinite(float(bbox[0])) and math.isfinite(float(bbox[2]))
                     and float(bbox[2]) > float(bbox[0])
                     and math.isfinite(float(bbox[1])) and math.isfinite(float(bbox[3]))
                     and float(bbox[3]) > float(bbox[1]))
        except (TypeError, ValueError):
            valid = False
        terms["geometry_quality"] = 1.0 if valid else 0.0
    else:
        terms["geometry_quality"] = 0.0
    terms["calibrated_confidence"] = None      # A3 — luôn loại
    terms["contextual_consistency"] = g.support
    score, used, missing = final_score(terms, weights)
    return {"final": score, "used": used, "missing": missing,
            "terms": {k: v for k, v in terms.items()}}


def _conservative_arbitrate(groups, rep, **_kwargs):
    """Mixed/unknown: chỉ verified re-read giải được xung đột (bằng chứng ảnh);
    không đoán."""
    notes = ["phân loại mixed/unknown — arbiter bảo thủ, chỉ verified re-read"]
    eligible = [g.index for g in groups if g.verified]
    if not eligible:
        return [], "conflict", "mixed_conflict_no_image_evidence", notes
    return eligible, "resolve", "mixed_resolved_by_reread", notes


_ARBITRATORS = {
    CLASS_NUMERIC: numeric.eligible_groups,
    CLASS_VIETNAMESE: text_mod.eligible_groups,
    CLASS_ENGLISH: text_mod.eligible_groups,
    CLASS_TECHNICAL: technical.eligible_groups,
}


def _build_groups(cand_views, ver_by_id):
    """Gom ứng viên phi-rỗng thành nhóm literal text (thứ tự = first seen)."""
    order = OrderedDict()
    for c in cand_views:
        if not c["text"].strip():
            continue
        order.setdefault(c["text"], []).append(c)
    groups = []
    for index, (text, members) in enumerate(order.items()):
        statuses = {ver_by_id.get(m["rec_id"]) for m in members}
        groups.append(GroupInfo(
            index=index, text=text,
            rec_ids=tuple(m["rec_id"] for m in members),
            # R5: ứng viên recovery KHÔNG được tính là engine độc lập —
            # chúng là bằng chứng bổ trợ, không phải lượt đọc thứ hai.
            engines=frozenset(m["engine"] for m in members
                              if m["engine"] and m.get("source") != "recovery"),
            variant_refs=frozenset(m["variant_ref"] for m in members
                                   if m["variant_ref"]),
            verified="verified" in statuses,
            unresolved="unresolved" in statuses))
    return groups, order


def _arbitrate(classification, groups, rep, options):
    if classification == CLASS_TECHNICAL:
        return technical.eligible_groups(
            groups, rep, min_distinct_engines=options.min_distinct_engines,
            technical_require_stability=options.technical_require_stability)
    arbiter = _ARBITRATORS.get(classification, _conservative_arbitrate)
    return arbiter(groups, rep,
                   min_distinct_engines=options.min_distinct_engines)


def decide_regions(recognized, verified=None, region_bboxes=None,
                   options: DecisionOptions | None = None,
                   recovery=()) -> DecisionResult:
    """Phân xử mọi region đã recognized của MỘT ảnh.

    recognized:    RecognitionResult (object hoặc dict cùng shape).
    verified:      VerificationResult hoặc None (verification bị skip/lỗi).
    region_bboxes: {region: bbox pixel ảnh nguồn | None} — hình học scoring
                   + clustering R1.
    recovery:      ứng viên recovery Phase 09 (R5) — iterable dict
                   {rec_id|candidate_id, region|None, text,
                   state: verified|inferred, engine?}. Recovery PHẢI đi qua
                   Decision Engine (không tự phát hành row) và KHÔNG được tính
                   là engine độc lập.
    """
    options = options or DecisionOptions()
    weights = options.weights or DecisionWeights()
    events: list = []
    region_bboxes = region_bboxes or {}

    regions = tuple(_get(recognized, "regions", ()) or ())
    candidates = tuple(_get(recognized, "candidates", ()) or ())
    image_sha = str(_get(recognized, "image_sha256", "") or "")
    frame_id = int(_get(recognized, "frame_id", 0) or 0)

    # --- R5: đưa ứng viên recovery vào view chung, không bỏ qua engine ------
    rec_views = []
    rec_status = {}
    for rc in (recovery or ()):
        rid = str(_get(rc, "rec_id", "") or _get(rc, "candidate_id", "") or "")
        if not rid:
            continue
        state = str(_get(rc, "state", "") or "")
        rkey = str(_get(rc, "region", "") or "") or f"recovery:{rid}"
        rec_views.append({
            "rec_id": rid, "region": rkey,
            "engine": str(_get(rc, "engine", "") or "") or "recovery",
            "text": str(_get(rc, "text", "") or ""),
            "agreement_group": None, "variant_ref": "",
            "confidence": _get(rc, "confidence_raw"),
            "source": "recovery"})
        rec_status[rid] = (
            "verified" if state == "verified" else "inferred")

    if not regions and not rec_views:
        return DecisionResult("not_applicable", image_sha, frame_id, (), (), {
            "decision_version": DECISION_VERSION, "state": "not_applicable",
            "regions": 0,
            "note": "recognized không có region/ứng viên recovery nào — "
                    "không phân xử."},
            tuple(events))

    cand_views = [_candidate_view(c) for c in candidates] + rec_views
    ver_by_id = _verification_view(verified)
    reread_ids = _reread_ids(verified)
    for rid, st in rec_status.items():
        ver_by_id.setdefault(rid, st)

    by_region: dict = {}
    for v in cand_views:
        by_region.setdefault(v["region"], []).append(v)

    recognized_keys = []
    consensus_by_region = {}
    for rs in regions:
        rk = str(_get(rs, "region", "") or "")
        if not rk or str(_get(rs, "status", "") or "") != "recognized":
            continue
        recognized_keys.append(rk)
        cid = _get(rs, "consensus_id", None)
        if cid is not None:
            consensus_by_region[rk] = str(cid)
    recognized_set = set(recognized_keys)

    # --- R1: gom region thành vùng chữ thực tế TRƯỚC khi phân xử ------------
    # Region chồng lấn bbox + cùng text (duplicate detection) ⇒ MỘT phân xử,
    # MỘT row. Chữ giống nhau ở vị trí khác (không chồng lấn) ⇒ không gộp.
    rep_texts = {}
    for rk in recognized_keys:
        counts = {}
        for v in by_region.get(rk, ()):
            t = (v["text"] or "").strip()
            if t:
                counts[t] = counts.get(t, 0) + 1
        if counts:
            #most-common literal; hòa ⇒ text alphabet đầu tiên (deterministic)
            rep_texts[rk] = max(sorted(counts), key=lambda t: counts[t])

    member_to_primary = {rk: rk for rk in recognized_keys}
    group_notes = []
    if options.enable_grouping and len(recognized_keys) > 1:
        bboxes = {rk: region_bboxes.get(rk) for rk in recognized_keys
                  if region_bboxes.get(rk)}
        member_to_primary, group_notes = grouping.cluster_regions(
            bboxes, rep_texts)

    clusters = OrderedDict()   # primary -> [members] (thứ tự region ổn định)
    for rk in recognized_keys:
        clusters.setdefault(member_to_primary.get(rk, rk), []).append(rk)
    for view in rec_views:
        rkey = view["region"]
        if rkey not in recognized_set and rkey not in clusters:
            clusters[rkey] = [rkey]   # region recovery tổng hợp (bbox None)
    merged_clusters = {p: list(m) for p, m in clusters.items() if len(m) > 1}

    # --- Gom nhóm ứng viên theo cluster (một lần, dùng cho scoring+arbiter) --
    region_groups = {}
    for primary, members in clusters.items():
        merged = []
        for m in members:
            merged.extend(by_region.get(m, []))
        groups, _ = _build_groups(merged, ver_by_id)
        region_groups[primary] = groups

    # --- Cross-region support (bằng chứng ngữ cảnh — không sao chép text) ----
    support_map = {}
    if options.enable_cross_region:
        group_texts = {f"{rk}|{g.index}": g.text
                       for rk, gs in region_groups.items() for g in gs}
        if group_texts:
            # bbox keyed theo group-key (region|index) — crossregion.so đo
            # chiều cao theo từng nhóm text, map về region gốc.
            group_bboxes = {key: region_bboxes.get(key.split("|", 1)[0])
                            for key in group_texts}
            support_map = crossregion.cross_region_support(group_texts,
                                                           group_bboxes)

    decisions = []
    unresolved = []
    counts = {"verified": 0, "accepted": 0, "searchable": 0,
              "conflict": 0, "unresolved": 0, "deferred": 0}
    class_counts = {}
    reread_attempted = 0

    def _error_decision(region, merged_views, exc):
        events.append(_ev(EventLevel.ERROR, "decision_region_error",
                          f"Region '{region}' lỗi phân xử: "
                          f"{type(exc).__name__}: {exc} — giữ consensus, "
                          f"đánh dấu unresolved.", {"region": region}))
        return RegionDecision(
            region=region, classification=CLASS_MIXED,
            state=STATE_UNRESOLVED, selected_rec_id=None,
            selected_text=None, reason="decision_error",
            candidates=tuple({"rec_id": c["rec_id"], "engine": c["engine"],
                              "text": c["text"],
                              "confidence": c.get("confidence"),
                              "source": c.get("source", "")}
                             for c in merged_views))

    def _handle(decision):
        nonlocal reread_attempted
        decisions.append(decision)
        counts[decision.state] = counts.get(decision.state, 0) + 1
        class_counts[decision.classification] = \
            class_counts.get(decision.classification, 0) + 1
        if decision.state in (STATE_CONFLICT, STATE_UNRESOLVED):
            # R3: conflict/unresolved PHẢI ghi nhận đã thử re-read chưa.
            rec_ids = {c["rec_id"] for c in decision.candidates if c["rec_id"]}
            attempted = bool(rec_ids & reread_ids)
            if attempted:
                reread_attempted += 1
            else:
                events.append(_ev(
                    EventLevel.WARNING, "conflict_without_reread",
                    f"Region '{decision.region}': {decision.state} mà chưa có "
                    f"bằng chứng re-read nào — cần re-read vùng ảnh + ký tự "
                    f"tranh chấp trước khi kết luận.",
                    {"region": decision.region}))
            unresolved.append({
                "region": decision.region,
                "classification": decision.classification,
                "reason": decision.reason,
                "bbox": list(region_bboxes[decision.region])
                        if region_bboxes.get(decision.region) else None,
                "candidates": [dict(c) for c in decision.candidates],
                "disputed": [dict(d) for d in decision.disputed],
                "reread_attempted": attempted,
            })

    for primary, members in clusters.items():
        merged = []
        for m in members:
            merged.extend(by_region.get(m, []))
        try:
            decision = _decide_one_region(
                primary, merged, ver_by_id,
                consensus_by_region.get(primary), region_bboxes.get(primary),
                region_groups.get(primary), support_map, options, weights,
                events)
        except Exception as exc:  # noqa: BLE001 — region lỗi không sập cả ảnh
            decision = _error_decision(primary, merged, exc)
        if len(members) > 1:
            decision = replace(
                decision,
                notes=decision.notes
                + (f"gộp cluster R1 — members: {', '.join(members)}",))
        _handle(decision)

    state = "success" if decisions else "not_applicable"
    report = {
        "decision_version": DECISION_VERSION,
        "state": state,
        "image_sha256": image_sha,
        "frame_id": frame_id,
        "regions": len(decisions),
        "counts": counts,
        "classifications": class_counts,
        "unresolved": len(unresolved),
        "options": options.to_dict(),
        "clusters": merged_clusters,
        "grouping": {"version": grouping.GROUPING_VERSION,
                     "enabled": options.enable_grouping,
                     "merged_clusters": len(merged_clusters),
                     "notes": group_notes},
        "recovery": {"candidates": len(rec_views),
                     "synthetic_regions": sum(
                         1 for p in clusters if p not in recognized_set)},
        "reread": {"attempted_unresolved_regions": reread_attempted},
        "limitations": LIMITATIONS,
        "note": "Báo cáo thực thi — decision chỉ LỰA chọn ứng viên có bằng "
                "chứng; không tuyên bố text đã chọn là đúng tuyệt đối "
                "(chưa có GT/calibration — A3).",
    }
    return DecisionResult(state, image_sha, frame_id, tuple(decisions),
                          tuple(unresolved), report, tuple(events))


def _disputed_details(groups, rep):
    """R3: với mỗi nhóm đối thủ, ghi khác biệt cấp từ + vị trí ký tự tranh
    chấp so với nhóm đại diện — dữ liệu cho bước re-read vùng ảnh + ký tự
    tranh chấp (không tự sửa text)."""
    out = []
    for g in groups:
        if g.index == rep.index:
            continue
        cd = char_diff(rep.text, g.text)
        wd = word_diff(rep.text, g.text)
        out.append({"text": g.text, "vs_representative": rep.text,
                    "char_kind": cd.get("kind"),
                    "char_positions": [list(p) for p in cd.get("positions", ())],
                    "word_kind": wd.get("kind"),
                    "structural": bool(cd.get("kind") == "structural"
                                       or wd.get("structural"))})
    return tuple(out)


def _quality_ok(text, calibrated_max) -> bool:
    """Quality gate cho một lượt đọc đơn lẻ ⇒ searchable: có ≥2 chữ cái,
    không dominated bởi nhiễu, và confidence hiệu chỉnh theo engine ≥0.5
    (không có confidence ⇒ chỉ gate hình thức)."""
    letters = sum(1 for c in text if c.isalpha())
    if letters < 2:
        return False
    noise = sum(1 for c in text if c in "…•·~=*_")
    if noise > letters:
        return False
    if calibrated_max is None:
        return letters >= 4
    return calibrated_max >= 0.5


def _search_decision(make_decision, groups, rep, region_engines, bbox,
                     weights, options, cand_views):
    """Phân xử search-oriented cho MỘT region (V4 — master prompt §2/§3).

    Thứ tự bằng chứng (không bao giờ sửa/sinh text — chỉ LỰA chọn):
    1. verified re-read (Phase 08) duy nhất ⇒ verified.
    2. ≥ min_distinct_engines engine độc lập cùng MỘT literal ⇒ verified.
    3. đồng thuận từng vị trí từ qua ≥ min_distinct_engines engine
       (search_label_consensus) ⇒ verified; literal phát hành là biến thể
       "sạch nhất" trong các literal quan sát được cùng lớp fold.
    4. mọi ứng viên cùng một lớp fold (khác dấu/đầu dòng) ⇒ searchable
       (giá trị tìm kiếm cao, chắc chắn một phần) nếu qua quality gate.
    5. nhiều lớp fold mâu thuẫn không đồng thuận ⇒ unresolved (review).
    """
    region_variants = len({v for g in groups for v in g.variant_refs})
    min_eng = max(1, options.min_distinct_engines)

    def score_of(g):
        return _score_group(g, groups, region_engines, region_variants,
                            bbox, weights)

    verified_groups = [g for g in groups if g.verified]
    if len(verified_groups) == 1:
        return make_decision(verified_groups[0], STATE_VERIFIED,
                             "independent_reread_verified",
                             score=score_of(verified_groups[0]))
    if len(verified_groups) > 1:
        return make_decision(None, STATE_UNRESOLVED,
                             "multiple_verified_conflict")

    meta_by_rec = {c["rec_id"]: (c.get("confidence"), c.get("engine"))
                   for c in cand_views}

    def calibrated_max(g):
        vals = []
        for rid in g.rec_ids:
            conf, eng = meta_by_rec.get(rid, (None, None))
            cal = calibrated_confidence(conf, eng)
            if cal is not None:
                vals.append(cal)
        return max(vals) if vals else None

    def literal_key(text):
        # literal "sạch": không dẫn đầu bằng ký tự ngoài chữ, ưu tiên có dấu,
        # sau đó alphabet — deterministic.
        return (bool(re.match(r"^[\W_]+", text)),
                -int(has_vietnamese_marks(text)), text)

    classes = OrderedDict()
    for g in groups:
        classes.setdefault(fold_for_match(g.text), []).append(g)

    # 2) đồng thuận literal qua ≥ min_eng engine độc lập ⇒ verified.
    for members in classes.values():
        by_literal = OrderedDict()
        for g in members:
            by_literal.setdefault(g.text, set()).update(g.engines)
        for text, engines in by_literal.items():
            if len(engines) >= min_eng:
                g = next(x for x in members if x.text == text)
                return make_decision(g, STATE_VERIFIED,
                                     "cross_engine_literal_agreement",
                                     score=score_of(g))

    # 3) đồng thuận từng từ ⇒ verified (literal sạch nhất cùng lớp fold).
    label = text_mod.search_label_consensus(groups, min_eng)
    if label is not None:
        same_fold = [g for g in groups
                     if fold_for_match(g.text) == fold_for_match(label.text)]
        text = sorted([g.text for g in same_fold] or [label.text],
                      key=literal_key)[0]
        g = next((x for x in groups if x.text == text), label)
        return make_decision(g, STATE_VERIFIED,
                             "cross_engine_word_agreement", score=score_of(g))

    # 4) một lớp fold duy nhất ⇒ searchable theo quality gate.
    if len(classes) == 1:
        dominant = groups
        literals = {g.text for g in dominant}
        g = min(dominant, key=lambda x: (-len(x.engines), literal_key(x.text)))
        if _quality_ok(g.text, calibrated_max(g)):
            reason = ("search_normalized_agreement" if len(literals) > 1
                      else "single_reading_searchable")
            return make_decision(g, STATE_SEARCHABLE, reason)
        return make_decision(
            None, STATE_UNRESOLVED,
            "insufficient_quality_normalized" if len(literals) > 1
            else "insufficient_quality_single_reading")

    # 5) nhiều lớp fold mâu thuẫn, không đồng thuận literal/từ ⇒ review.
    return make_decision(None, STATE_UNRESOLVED, "search_multi_reading_conflict",
                         notes=[g.text for g in groups])


def _decide_one_region(region, cand_views, ver_by_id, consensus_id, bbox,
                       groups, support_map, options, weights, events):
    cand_records = tuple({"rec_id": c["rec_id"], "engine": c["engine"],
                          "text": c["text"], "confidence": c.get("confidence"),
                          "source": c.get("source", "")} for c in cand_views)
    if groups is None:
        groups, _ = _build_groups(cand_views, ver_by_id)
    if not groups:
        return RegionDecision(
            region=region, classification=CLASS_MIXED, state=STATE_UNRESOLVED,
            selected_rec_id=None, selected_text=None,
            reason="no_nonempty_candidate", candidates=cand_records)

    # Cross-region support cho từng nhóm (contextual term — §9).
    groups = tuple(
        GroupInfo(index=g.index, text=g.text, rec_ids=g.rec_ids,
                  engines=g.engines, variant_refs=g.variant_refs,
                  verified=g.verified, unresolved=g.unresolved,
                  support=(support_map.get(f"{region}|{g.index}", {})
                           or {}).get("support"))
        for g in groups)

    rep = _representative(list(groups))
    classification = classify_region(rep.text)
    region_engines = len({e for g in groups for e in g.engines})
    region_variants = len({v for g in groups for v in g.variant_refs})

    def selected_rec(g: GroupInfo) -> str:
        if consensus_id and consensus_id in g.rec_ids:
            return consensus_id
        return g.rec_ids[0]

    def make_decision(g: GroupInfo | None, state: str, reason: str,
                      notes=(), score=None):
        disputed = ()
        if state in (STATE_CONFLICT, STATE_UNRESOLVED) and len(groups) > 1:
            disputed = _disputed_details(groups, rep)
        if options.search_text_only and g is not None and not any(ch.isalpha() for ch in g.text):
            # A competing label still needs review, even if a number won.
            g, state, reason = None, STATE_UNRESOLVED, "search_label_conflict"
        return RegionDecision(
            region=region, classification=classification, state=state,
            selected_rec_id=selected_rec(g) if g is not None else None,
            selected_text=g.text if g is not None else None,
            reason=reason, score=score, candidates=cand_records,
            groups=groups, notes=tuple(notes), disputed=disputed)

    if options.search_text_only and not any(ch.isalpha() for g in groups for ch in g.text):
        return make_decision(None, "deferred", "search_non_text")

    # --- V4 search-oriented (master prompt §2): verified | searchable |
    # unresolved. deferred đã xử lý ở trên. Không bắt mọi engine đồng thuận
    # tuyệt đối; một candidate đủ chất lượng được phát hành cho SEARCH. ------
    if options.search_text_only:
        return _search_decision(make_decision, groups, rep, region_engines,
                                bbox, weights, options, cand_views)

    # 1) Bằng chứng ảnh (verified re-read) là mạnh nhất.
    verified_groups = [g for g in groups if g.verified]
    if len(groups) == 1:
        # R4: MỘT ứng viên KHÔNG tự động là bằng chứng — accepted chỉ khi có
        # ≥ min_distinct_engines engine độc lập cùng đọc một phía; verified
        # re-read vẫn là bằng chứng ảnh mạnh nhất.
        g = groups[0]
        if g.verified:
            score = _score_group(g, groups, region_engines, region_variants,
                                 bbox, weights)
            return make_decision(g, STATE_VERIFIED,
                                 "single_reading_verified", score=score)
        if g.unresolved:
            return make_decision(
                None, STATE_UNRESOLVED, "single_reading_phase08_unresolved")
        if len(g.engines) >= max(1, options.min_distinct_engines):
            score = _score_group(g, groups, region_engines, region_variants,
                                 bbox, weights)
            return make_decision(g, STATE_ACCEPTED,
                                 "single_group_engine_agreement", score=score)
        events.append(_ev(
            EventLevel.INFO, "single_candidate_not_evidence",
            f"Region '{region}': chỉ có một lượt đọc của một engine, không có "
            f"verified re-read — chưa đủ bằng chứng, giữ unresolved "
            f"(confidence cao ≠ đúng).", {"region": region}))
        return make_decision(
            None, STATE_UNRESOLVED, "insufficient_evidence_single_candidate")
    if options.search_text_only and not verified_groups:
        label = text_mod.search_label_consensus(groups, options.min_distinct_engines)
        if label is not None:
            return make_decision(label, STATE_ACCEPTED, "search_word_consensus")
    if options.lean and not verified_groups and classification in (CLASS_VIETNAMESE, CLASS_ENGLISH):
        consensus = text_mod.independent_consensus(groups, options.min_distinct_engines)
        if consensus is not None:
            return make_decision(consensus, STATE_ACCEPTED, "independent_text_consensus")
        return make_decision(None, STATE_CONFLICT, "text_no_unique_consensus")
    if len(verified_groups) == 1:
        g = verified_groups[0]
        score = _score_group(g, groups, region_engines, region_variants,
                             bbox, weights)
        return make_decision(g, STATE_VERIFIED,
                             "independent_reread_verified", score=score)
    if len(verified_groups) > 1:
        events.append(_ev(
            EventLevel.WARNING, "multiple_verified_conflict",
            f"Region '{region}': {len(verified_groups)} nhóm cùng claimed "
            f"verified re-read nhưng text mâu thuẫn — không đánh dấu cả hai; "
            f"chuyển review.", {"region": region}))
        return make_decision(None, STATE_CONFLICT, "multiple_verified_conflict",
                             notes=[g.text for g in verified_groups])

    # 2) Xung đột thật sự — arbiter theo phân loại.
    eligible, outcome, reason, notes = _arbitrate(classification, list(groups),
                                                  rep, options)
    if outcome != "resolve" or not eligible:
        state = STATE_CONFLICT if outcome == "conflict" else STATE_UNRESOLVED
        return make_decision(None, state, reason, notes=notes)

    eligible_groups = [g for g in groups if g.index in set(eligible)]
    if len(eligible_groups) == 1:
        g = eligible_groups[0]
        score = _score_group(g, groups, region_engines, region_variants,
                             bbox, weights)
        return make_decision(g, STATE_ACCEPTED, reason, notes=notes,
                             score=score)

    # 3) Nhiều nhóm đủ bằng chứng — xếp hạng evidence score (KHÔNG phải raw
    #    confidence); thua tuyệt đối ⇒ conflict, không đoán.
    scored = []
    for g in eligible_groups:
        score = _score_group(g, groups, region_engines, region_variants,
                             bbox, weights)
        scored.append((g, score))
    scored.sort(key=lambda pair: (-(pair[1]["final"] or 0.0), pair[0].index))
    top, top_score = scored[0]
    if len(scored) > 1 and top_score["final"] is not None \
            and scored[1][1]["final"] is not None \
            and abs(top_score["final"] - scored[1][1]["final"]) < 1e-9:
        events.append(_ev(
            EventLevel.INFO, "decision_score_tie",
            f"Region '{region}': điểm bằng chứng hòa giữa các nhóm đủ điều "
            f"kiện — không chọn, chuyển review.", {"region": region}))
        return make_decision(None, STATE_CONFLICT, "decision_score_tie",
                             notes=list(notes))
    return make_decision(top, STATE_ACCEPTED,
                         f"{reason};score_ranked", notes=notes,
                         score=top_score)