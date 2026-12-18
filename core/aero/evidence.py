"""EvidenceStore — bằng chứng metadata trong bộ nhớ, KHÔNG persist nội dung.

Amendment 7 (duyệt 18/12/2026): lưu trữ bền ảnh khách hàng / crops / text trích
xuất TẮT mặc định cho tới khi privacy & retention policy được duyệt
(DECISION_LOG A11/O9). Store này chỉ giữ reference (hash, kích thước, metric
metadata) trong bộ nhớ của một lần chạy; `persist_content=False` nghĩa là
không bao giờ ghi pixel/text ra đĩa.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvidenceRef:
    """Reference trỏ đến bằng chứng mà KHÔNG mang nội dung khách hàng."""

    kind: str                 # "image_sha" | "analysis_snapshot" | ...
    sha256: str
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "sha256": self.sha256, "meta": dict(self.meta)}


class EvidenceStore:
    """Store in-process, metadata-only. persist_content=True bị từ chối có lý do."""

    def __init__(self, persist_content: bool = False):
        self.persist_content = bool(persist_content)
        self._refs: list[EvidenceRef] = []

    def add(self, ref: EvidenceRef) -> EvidenceRef:
        self._refs.append(ref)
        return ref

    def refs(self) -> list[dict]:
        return [ref.to_dict() for ref in self._refs]

    def snapshot(self) -> dict:
        """Metadata-only snapshot (JSON-safe) cho profile/báo cáo."""
        return {"persist_content": self.persist_content, "refs": self.refs(),
                "note": "metadata-only; persist nội dung ảnh/crop/text bị chặn tới khi "
                        "có privacy & retention policy được duyệt (Amendment 7)"}