"""BudgetLedger — nền tảng budget thời gian/số vùng (Task 1, MASTER_SPEC B.1).

Phase 01: ledger ghi tiêu thụ và cho phép controller dừng stage tùy chọn khi
vượt ngân sách. Enforcement chi tiết theo stage là việc các phase sau.

Phase 10: thêm `GlobalBudgets` — ngân sách HARD toàn cục xuyên stage (số lần
inference, attempt recovery, tổng pixel cho consumer tùy chọn) + helper
`apply_global_budgets` ép budget từng stage vào trần global. Thời gian VẪN
advisory (BudgetLedger ở trên); hard budgets ở đây là số đếm, không phải thời
gian — chống retry loop bằng `stage_attempts_limit` (mỗi stage chạy đúng N
lần, mặc định 1 — controller không tự retry).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace


@dataclass
class BudgetLedger:
    stage_time_budget_seconds: float | None = None
    total_time_budget_seconds: float | None = None
    started_at: float = field(default_factory=time.perf_counter)
    stage_seconds: dict = field(default_factory=dict)

    def record(self, stage: str, seconds: float) -> None:
        self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.0) + float(seconds)

    @property
    def total_seconds(self) -> float:
        return time.perf_counter() - self.started_at

    def stage_exceeded(self, stage: str) -> bool:
        if self.stage_time_budget_seconds is None:
            return False
        return self.stage_seconds.get(stage, 0.0) >= self.stage_time_budget_seconds

    def total_exceeded(self) -> bool:
        if self.total_time_budget_seconds is None:
            return False
        return self.total_seconds >= self.total_time_budget_seconds

    def to_dict(self) -> dict:
        return {
            "stage_time_budget_seconds": self.stage_time_budget_seconds,
            "total_time_budget_seconds": self.total_time_budget_seconds,
            "stage_seconds": {k: round(v, 4) for k, v in self.stage_seconds.items()},
            "total_seconds": round(self.total_seconds, 4),
        }


@dataclass(frozen=True)
class GlobalBudgets:
    """Ngân sách HARD toàn cục xuyên stage (Phase 10, spec §9).

    Khác `BudgetLedger` (thời gian — ADVISORY): các budget ở đây là SỐ ĐẾM,
    được enforce cứng bởi controller `run_ocr` trước khi gọi từng stage:

    - `max_inference_calls`: tổng số lần inference toàn pipeline
      (recognition + recovery redetection). None = không giới hạn.
    - `max_recovery_attempts`: trần mọi bộ đếm attempt của recovery
      (recognitions/redetections/reverify/gap signals). None = không giới hạn.
    - `max_total_pixels`: trần pixel cho consumer TÙY CHỌN (recovery
      redetection). Enforcement planning-level đã có sẵn trong
      `resolution.py` (`max_pixels_per_tile` = hard,
      `max_total_planned_pixels` = advisory); controller chỉ dùng con số này
      để gate consumer tùy chọn + báo cáo tiêu thụ. None = không giới hạn.
    - `stage_attempts_limit`: mỗi stage chạy tối đa N lần — chống retry loop
      (mặc định 1: controller KHÔNG tự retry stage nào).
    """

    max_inference_calls: int | None = None
    max_recovery_attempts: int | None = None
    max_total_pixels: int | None = None
    stage_attempts_limit: int = 1

    def to_dict(self) -> dict:
        return {
            "max_inference_calls": self.max_inference_calls,
            "max_recovery_attempts": self.max_recovery_attempts,
            "max_total_pixels": self.max_total_pixels,
            "stage_attempts_limit": self.stage_attempts_limit,
        }


def _shrink(options, field_name: str, cap: int, notes: list, why: str):
    """Ép `options.field_name` ≤ `cap` (None = unlimited ⇒ thay bằng cap).
    Trả về options mới (frozen dataclass — dùng `replace`)."""
    cur = getattr(options, field_name, None)
    if cur is None:
        return replace(options, **{field_name: cap}), f"{field_name} unlimited → hard cap {cap} ({why})"
    if cur > cap:
        return replace(options, **{field_name: cap}), f"{field_name} {cur} → {cap} ({why})"
    return options, None


def apply_global_budgets(recognition_budget=None, recovery_options=None,
                         budgets: GlobalBudgets | None = None):
    """Ép budget từng stage vào trần `GlobalBudgets` — SHRINK RECOVERY TRƯỚC,
    không bao giờ để recovery bỏ đói recognition (spec §9 anti-starvation).

    Nhận `RecognitionBudget` (chứa `max_inference_calls` HARD) và
    `RecoveryOptions` (các bộ đếm attempt). Trả về
    `(recognition_budget, recovery_options, notes)` — notes là danh sách chuỗi
    mô tả mọi lần shrink (đưa vào ExecutionReport).

    Thứ tự ưu tiên inference pool:
    1. Recognition nhận phần của nó trước (`max_inference_calls` của
       RecognitionBudget, hoặc toàn bộ trần global nếu budget=None/unlimited —
       lúc đó controller TẠO mới RecognitionBudget với cap, vì trần global là
       HARD theo định nghĩa).
    2. Recovery chỉ nhận phần còn lại; nếu recognition đã dùng hết trần ⇒
       recovery inference = 0 + note (không starvation chiều ngược lại).
    """
    notes: list = []
    rec_budget, rec_opts = recognition_budget, recovery_options
    if budgets is None:
        return rec_budget, rec_opts, notes

    # recovery_options=None mà có global budget liên quan recovery ⇒ tạo mặc
    # định để ép budget (không thì stage dùng default KHÔNG bị cap — lỗ hổng)
    if rec_opts is None and (budgets.max_recovery_attempts is not None
                             or budgets.max_inference_calls is not None):
        from core.aero.quality.recovery import RecoveryOptions  # lazy, cùng package
        rec_opts = RecoveryOptions()
        notes.append("recovery_options=None → tạo mặc định để áp global budget")

    if budgets.max_inference_calls is not None:
        cap = budgets.max_inference_calls
        rec_share = getattr(rec_budget, "max_inference_calls", None) \
            if rec_budget is not None else None
        if rec_share is None:
            # recognition unlimited (hoặc không có budget object) ⇒ trần global
            # HARD áp cho recognition; recovery inference = 0
            if rec_budget is None:
                from core.aero.recognizers.recognition import RecognitionBudget  # lazy, cùng package
                rec_budget = RecognitionBudget(max_inference_calls=cap)
                notes.append(f"recognition_budget=None → tạo mới với "
                             f"max_inference_calls={cap} (global hard cap)")
            else:
                rec_budget, note = _shrink(rec_budget, "max_inference_calls", cap,
                                           notes,
                                           "global inference cap, recognition unlimited")
                if note:
                    notes.append(note)
            remaining = 0
            notes.append("global inference cap hết cho recognition "
                         "⇒ recovery inference = 0")
        else:
            if rec_share > cap:
                rec_budget, note = _shrink(rec_budget, "max_inference_calls", cap,
                                           notes, "global inference cap")
                if note:
                    notes.append(note)
            remaining = max(0, cap - rec_share)
        # recovery inference share = phần còn lại (0 ⇒ cắt recognitions/
        # redetections của recovery — chúng chạy inference)
        if rec_opts is not None:
            for f in ("max_recognitions", "max_redetections"):
                rec_opts, note = _shrink(rec_opts, f, remaining, notes,
                                         "global inference cap còn lại")
                if note:
                    notes.append(note)

    if budgets.max_recovery_attempts is not None and rec_opts is not None:
        for f in ("max_gap_signals", "max_redetections", "max_recognitions",
                  "max_reverify_calls"):
            if not hasattr(rec_opts, f):
                continue
            rec_opts, note = _shrink(rec_opts, f, budgets.max_recovery_attempts,
                                     notes, "max_recovery_attempts")
            if note:
                notes.append(note)

    return rec_budget, rec_opts, notes