"""BudgetLedger — nền tảng budget thời gian/số vùng (Task 1, MASTER_SPEC B.1).

Phase 01: ledger ghi tiêu thụ và cho phép controller dừng stage tùy chọn khi
vượt ngân sách. Enforcement chi tiết theo stage là việc các phase sau.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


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