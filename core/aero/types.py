"""Data contracts của AERO V2 (MASTER_SPEC Phần B) — immutable, JSON-serializable.

Phase 01 chỉ định nghĩa những contract cần cho Image Intelligence + controller
tối thiểu. Không tạo type placeholder cho phase sau (DEVELOPMENT_RULES 6.4).

Quy ước hệ tọa độ ( CoordinateSpace) — bắt buộc cho mọi stage V2:
- "source":     tọa độ pixel của TỆP GỐC, trước áp dụng EXIF orientation.
- "normalized": tọa độ pixel sau EXIF-orientation (ảnh chuẩn hóa mà mọi stage
  V2 làm việc). Orientation 5–8 làm đổi width/height giữa hai không gian.
- Ánh xạ source↔normalized là phép hoán vị trục/đảo chiều Exact-nguyên
  (CoordinateMapper trong geometry.py); round-trip sai số = 0.
"""
from __future__ import annotations

import enum
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class ProcessingState(str, enum.Enum):
    """Trạng thái kết quả xử lý một input (Task 1/Task 8).

    Phase 10 (ARCHITECTURE §4) bổ sung 3 thành viên cho state machine controller:
    ABORTED (cancel/timeout tại boundary), DEGRADED (degrade mềm best-so-far),
    LEGACY_HANDOFF (chuyển legacy toàn item — seam Phase 11; controller Phase
    10 KHÔNG gọi legacy, thành viên dành cho state machine đầy đủ)."""

    SUCCESS = "success"          # mọi stage bắt buộc hoàn tất
    PARTIAL = "partial"          # có stage tùy chọn lỗi; measurement còn lại giữ nguyên
    FAILED = "failed"            # không profile được (input không đọc/unsupported/bomb)
    NOT_APPLICABLE = "not_applicable"  # ngoài phạm vi raster profiling (vd: EMF native)
    ABORTED = "aborted"          # cancel/timeout tại stage boundary — dừng sạch
    DEGRADED = "degraded"        # timeout/lỗi mềm — best-so-far rows + flags
    LEGACY_HANDOFF = "legacy_handoff"  # fallback legacy toàn item (Phase 11 seam)


class EventLevel(str, enum.Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


SOURCE_SPACE = "source"
NORMALIZED_SPACE = "normalized"

COORDINATE_CONVENTION = {
    "id": "aero-v1",
    "spaces": {
        SOURCE_SPACE: "pixel tệp gốc, trước EXIF orientation",
        NORMALIZED_SPACE: "pixel sau EXIF orientation (ảnh chuẩn hóa V2)",
    },
    "mapping": "affine exact-nguyên theo bảng EXIF orientation 1..8; round-trip = 0",
    "analysis_note": "metric toàn cục tính trên bản thu nhỏ có ghi rõ resolution; "
                     "metric cục bộ tính trên crop resolution-gốc rồi thu nhỏ có ghi rõ",
}


def sha256_file(path: Path | str, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    """Chuyển dataclass/Enum/tuple lồng nhau thành cấu trúc JSON-safe."""
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return {k: jsonable(v) for k, v in asdict(value).items()}
    return value


@dataclass(frozen=True)
class AeroConfig:
    """Config tường minh (khắc phục env-var toàn cục, AUDIT D8). defaults an toàn."""

    enabled: bool = False                 # kill-switch tổng; LUÔN mặc định False
    # Giới hạn phân tích
    analysis_max_side: int = 1600         # metric toàn cục tính trên bản thu ≤ này
    local_max_side: int = 512             # mỗi crop cục bộ thu ≤ này trước khi đo
    local_grid_rows: int = 3
    local_grid_cols: int = 3
    max_regions: int = 16                 # trần số vùng lấy mẫu (Task 5: bounded sampling)
    # Nền tảng budget (Task 1); None = không giới hạn
    stage_time_budget_seconds: float | None = None
    total_time_budget_seconds: float | None = None
    # Privacy (Amendment 7): mặc định KHÔNG persist nội dung ảnh/crop/text
    persist_content: bool = False
    evidence_dir: str = "data/aero/evidence"
    # Semantic routing (SigLIP) — experimental, mặc định TẮT; Phase 01 chưa triển khai
    siglip_enabled: bool = False
    # Text-presence hints (Task 6) — heuristic, mặc định bật (chỉ là hint)
    include_text_presence_hints: bool = True
    # --- Phase 02: Adaptive Resolution & Tiling ---------------------------------
    # Defaults = geometry neo legacy (ocr_router.py:19-21) — điểm neo tham chiếu
    # tài liệu hóa, KHÔNG phải cấu hình đã validate tối ưu (validated_optimal=False).
    tile_size: int = 2400                   # legacy anchor TILE
    tile_overlap: int = 240                 # legacy anchor (stride 2160)
    tile_padding: int = 0
    context_enabled: bool = True            # context pass thu toàn ảnh (1 tile)
    context_max_side: int = 1600
    multiscale: bool = False                # scale thực nghiệm, mặc định TẮT
    experimental_scales: tuple = (0.5,)     # chỉ dùng khi multiscale=True
    max_scales: int = 2
    max_tiles_per_scale: int = 64
    max_pixels_per_tile: int | None = None  # None = không giới hạn
    max_total_planned_pixels: int | None = None
    materialization_batch_size: int = 4
    # --- Phase 10: Global Controller & Layout ---------------------------------
    level_cap: str = "deep"      # fast | adaptive | deep (B.1) — trần escalation;
                                 # Phase 10 ghi nhận cap, CHƯA escalation theo
                                 # bằng chứng (calibration P12 chưa có)

    def to_dict(self) -> dict:
        return jsonable(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AeroConfig":
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in data.items() if k in known}
        if isinstance(kwargs.get("experimental_scales"), list):
            kwargs["experimental_scales"] = tuple(kwargs["experimental_scales"])
        return cls(**kwargs)


@dataclass(frozen=True)
class ImageInput:
    """Danh tính input — không chứa nội dung ảnh (metadata-only mặc định)."""

    path: str
    sha256: str
    bytes: int
    extension: str

    @classmethod
    def of(cls, path: Path | str) -> "ImageInput":
        p = Path(path)
        stat = p.stat()
        return cls(path=str(p), sha256=sha256_file(p), bytes=stat.st_size,
                   extension=p.suffix.lower())

    def to_dict(self) -> dict:
        return jsonable(self)


@dataclass(frozen=True)
class ImageEvidence:
    """Metadata nguồn + không gian tọa độ (Task 1/2). Không giữ pixel."""

    input: ImageInput
    source_size: tuple[int, int]          # (width, height) tệp gốc, trước EXIF
    normalized_size: tuple[int, int]      # sau EXIF orientation
    format: str | None                    # PIL format ("JPEG", "TIFF", ...)
    source_mode: str | None               # mode PIL của frame đầu ("RGB", "CMYK", ...)
    normalized_mode: str                  # mode sau chuẩn hóa ("RGB")
    n_frames: int = 1
    exif_orientation: int = 1             # tag 274; 0/None -> 1
    transparency: dict | None = None      # thống kê alpha nếu có (không destruction)
    loader: str = "pil"
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return jsonable(self)


@dataclass(frozen=True)
class AeroEvent:
    """Sự kiện structured (warning/error) — thay cho warnings.warn silent (AUDIT D10)."""

    stage: str
    level: EventLevel
    code: str
    message: str
    detail: dict | None = None

    def to_dict(self) -> dict:
        return jsonable(self)


@dataclass(frozen=True)
class StageLatency:
    stage: str
    seconds: float

    def to_dict(self) -> dict:
        return jsonable(self)


@dataclass(frozen=True)
class ImageProfile:
    """Kết quả có cấu trúc, tái lập được của Phase 01 (Task 8).

    Mọi metric mang method + resolution + limitations; không có threshold
    phân loại được bịa (Task 4/6).
    """

    profile_version: str
    state: ProcessingState
    input: dict | None = None
    evidence: dict | None = None
    geometry: dict | None = None
    global_quality: dict | None = None
    local_quality: dict | None = None
    text_presence_hints: dict | None = None
    coordinate_convention: dict = field(default_factory=lambda: dict(COORDINATE_CONVENTION))
    events: tuple[AeroEvent, ...] = ()
    stage_latencies: tuple[StageLatency, ...] = ()
    budgets: dict | None = None

    def to_dict(self) -> dict:
        return jsonable(self)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


@dataclass(frozen=True)
class ProfileResult:
    """Trả về của controller: state + profile (hoặc None khi FAILED/NOT_APPLICABLE) + events."""

    state: ProcessingState
    profile: ImageProfile | None
    events: tuple[AeroEvent, ...] = ()

    def to_dict(self) -> dict:
        return jsonable({
            "state": self.state,
            "profile": self.profile.to_dict() if self.profile else None,
            "events": [e.to_dict() for e in self.events],
        })

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)