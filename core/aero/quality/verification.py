"""Contracts Phase 08 — Text Quality & Semantic Verification.

TIÊU CHÍ TRẠNG THÁI (spec Phase 08 §5/§10 + ràng buộc operator 18/12/2026):
- `verified`   : CHỈ khi có bằng chứng ảnh độc lập — re-read crop bằng engine
  KHÁC engine đã nhận dạng (evidence kind "reread_crop") và gate invariant
  (check_diacritic/check_fill/technical_match) giữ nguyên văn/skeleton/số/dấu
  câu. Engine agreement (Phase 07) HOẶC dictionary match MỘT MÌNH KHÔNG BAO
  GIỜ nâng verified.
- `inferred`   : có proposal hợp gate (dictionary/vote/nfc) hoặc có corroboration
  cross-engine, nhưng thiếu bằng chứng ảnh — không sửa im lặng.
- `unresolved` : conflict chưa giải, proposal bị gate/từ chối, protected token
  bị đụng không có bằng chứng ảnh, hoặc không có bất kỳ evidence nào để kết luận.

BẤT BIẾN:
- Raw text/alternatives của Phase 07 bất biến — stage này CHỈ đọc, không sửa
  RecognitionResult; proposals mang before/proposed_text riêng.
- Không sinh text cho kết quả rỗng (empty recognition → không proposal).
- Không LLM (llm_calls=0 cố định; semantic gate LLM hoãn — O3).
- Output deterministic: proposal_id = sha256 nội dung, không timestamp/random.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core.aero.regions.detection import sha256_json
from core.aero.types import AeroEvent

VERIFY_VERSION = "aero-recognition-verify-08"
STAGE = "verify"

# Trạng thái candidate (ba tầng — operator scope)
STATUS_VERIFIED = "verified"
STATUS_INFERRED = "inferred"
STATUS_UNRESOLVED = "unresolved"

# TextTypeLabel — phân loại, không phải quyết định (spec §3)
TEXT_TYPES = ("document", "handwritten", "drawing", "identifier", "table", "unknown")

# Evidence kinds (spec §3: reread_crop|vote|dictionary|llm|protected_token;
# Phase 08 không dùng "llm" — bổ sung "unicode" cho normalization NFC lossless)
EVIDENCE_REREAD = "reread_crop"
EVIDENCE_VOTE = "vote"
EVIDENCE_DICTIONARY = "dictionary"
EVIDENCE_PROTECTED = "protected_token"
EVIDENCE_UNICODE = "unicode"

# Gates
GATE_CROSS_ENGINE_REREAD = "cross_engine_reread"
GATE_DICTIONARY = "dictionary_skeleton"
GATE_VOTE = "vote_skeleton"
GATE_NFC = "nfc_idempotent"
GATE_CHECK_DIACRITIC = "check_diacritic"
GATE_CHECK_FILL = "check_fill"

LIMITATIONS = (
    "verified chỉ đạt khi có re-read ảnh bằng engine khác; engine agreement "
    "hoặc dictionary match không bao giờ tự nâng verified (chưa có GT/calibration — A3).",
    "LLM semantic gate chưa chạy (llm_calls=0; ownership LLM repair chờ O3) — "
    "phạm vi Phase 08 là lexical/unicode/protection/vote gates.",
    "Garbage/unicode heuristics chưa validate bằng GT; flags chỉ để review, "
    "không drop và không tự sửa text.",
    "Downstream normalize_record sẽ NFC lần nữa — lossless với text đúng NFC "
    "(spec §5; ghi DECISION_LOG).",
)


@dataclass(frozen=True)
class VerifyOptions:
    """Cấu hình verification — nhỏ nhất có thể cho Phase 08."""

    dictionary_path: str | None = None     # mặc định correction_dictionary.json
    extra_terms: tuple = ()                # bổ sung terms (test/CLI)
    llm_calls: int = 0                     # Phase 08: luôn 0 (không LLM)
    enable_dictionary: bool = False
    enable_vote: bool = True
    lean: bool = False
    search_text_only: bool = False

    def to_dict(self) -> dict:
        return {"dictionary_path": self.dictionary_path,
                "extra_terms": list(self.extra_terms),
                "llm_calls": self.llm_calls,
                "enable_dictionary": self.enable_dictionary,
                "enable_vote": self.enable_vote,
                "lean": self.lean,
                "search_text_only": self.search_text_only,
                "verify_version": VERIFY_VERSION}


@dataclass(frozen=True)
class Evidence:
    """Một bằng chứng cho proposal/verdict. strength: image (re-read độc lập) |
    corroboration (phiếu nhiều engine) | heuristic (từ điển/normalization)."""

    kind: str          # reread_crop | vote | dictionary | protected_token | unicode
    ref: str           # engine:variant | term | danh sách engine | span
    strength: str      # image | corroboration | heuristic

    def to_dict(self) -> dict:
        return {"kind": self.kind, "ref": self.ref, "strength": self.strength}


@dataclass(frozen=True)
class CorrectionProposal:
    """Đề xuất sửa text — KHÔNG tự áp dụng; raw text bất biến, controller/
    người quyết định áp dụng qua state rules (spec §4)."""

    proposal_id: str
    rec_id: str
    before: str                  # raw text nguyên văn Phase 07
    proposed_text: str
    evidence: tuple              # tuple[Evidence]
    gate: str                    # gate đã chạy/chấp nhận (tên nguyên văn)
    state_after: str             # verified | inferred | review_required
    reason: str

    def to_dict(self) -> dict:
        return {"proposal_id": self.proposal_id, "rec_id": self.rec_id,
                "before": self.before, "proposed_text": self.proposed_text,
                "evidence": [e.to_dict() for e in self.evidence],
                "gate": self.gate, "state_after": self.state_after,
                "reason": self.reason}


@dataclass(frozen=True)
class CandidateVerification:
    """Phán quyết chất lượng cho MỘT RecCandidate Phase 07."""

    rec_id: str
    region: str
    engine: str
    before: str                  # raw text — bất biến, giữ nguyên văn
    status: str                  # verified | inferred | unresolved
    text_type: str               # TextTypeLabel — phân loại, không quyết định
    flags: tuple                 # suspicious_characters/unicode_non_nfc/garbage:*/
                                 # candidate_conflict/cross_engine_agreement/
                                 # protected_touched/reread_rejected/reread_confirmed
    proposals: tuple             # tuple[CorrectionProposal]
    evidence: tuple              # Evidence xác nhận (re-read match) — không sửa text
    protected: tuple             # tuple span dict (số/kích thước/đơn vị/... )

    def to_dict(self) -> dict:
        return {"rec_id": self.rec_id, "region": self.region, "engine": self.engine,
                "before": self.before, "status": self.status,
                "text_type": self.text_type, "flags": list(self.flags),
                "proposals": [p.to_dict() for p in self.proposals],
                "evidence": [e.to_dict() for e in self.evidence],
                "protected": [dict(s) for s in self.protected]}


@dataclass(frozen=True)
class VerificationReport:
    """Báo cáo thực thi verification MỘT ảnh — deterministic (không timestamp)."""

    state: str                   # success | partial | failed | not_applicable
    image_sha256: str
    frame_id: int
    candidates_total: int
    verified: int
    inferred: int
    unresolved: int
    proposals: int
    review_required: int         # proposals state_after=review_required
    conflicts: int               # regions có ≥2 text khác nhau
    protected_tokens: int        # tổng span protected phát hiện
    gates_run: tuple
    llm_calls_used: int
    dictionary_sources: tuple
    limitations: tuple = LIMITATIONS
    note: str = ("Báo cáo thực thi, không tuyên bố đã xác minh đúng text; "
                 "verified chỉ từ bằng chứng ảnh re-read (A3 chặn calibration).")

    def to_dict(self) -> dict:
        return {"state": self.state, "image_sha256": self.image_sha256,
                "frame_id": self.frame_id, "candidates_total": self.candidates_total,
                "verified": self.verified, "inferred": self.inferred,
                "unresolved": self.unresolved, "proposals": self.proposals,
                "review_required": self.review_required, "conflicts": self.conflicts,
                "protected_tokens": self.protected_tokens,
                "gates_run": list(self.gates_run), "llm_calls_used": self.llm_calls_used,
                "dictionary_sources": list(self.dictionary_sources),
                "limitations": list(self.limitations), "note": self.note}


@dataclass(frozen=True)
class VerificationResult:
    """Trả về của verification stage cho MỘT ảnh (mirror RecognitionResult)."""

    state: str
    image_sha256: str
    frame_id: int
    verifications: tuple         # tuple[CandidateVerification]
    report: VerificationReport
    events: tuple = ()           # tuple[AeroEvent]

    def to_dict(self) -> dict:
        return {"verification_version": VERIFY_VERSION,
                "state": self.state, "image_sha256": self.image_sha256,
                "frame_id": self.frame_id,
                "verifications": [v.to_dict() for v in self.verifications],
                "report": self.report.to_dict(),
                "events": [e.to_dict() for e in self.events]}

    def to_json(self, **kwargs) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


def proposal_id(image_sha256: str, frame_id: int, rec_id: str, gate: str,
                proposed_text: str, evidence_refs) -> str:
    """ID deterministic theo nội dung (không timestamp/random)."""
    return sha256_json({"image": image_sha256, "frame": frame_id, "rec": rec_id,
                        "gate": gate, "proposed": proposed_text,
                        "evidence": list(evidence_refs)})[:24]


def make_event(level, code: str, message: str, detail=None) -> AeroEvent:
    from core.aero.types import EventLevel
    return AeroEvent(STAGE, level if not isinstance(level, str) else EventLevel(level),
                     code, message, detail)
