"""InferenceCache — dedup kết quả inference detection theo danh tính HOÀN CHỈNH
(Phase 03, Task 6).

NGUYÊN TẮC:
- Khóa = detection_cache_key(image_sha256, frame_id, content_key,
  detector_key, config_hash, device) — đủ 6 chiều danh tính (spec Phase 03 Task 6):
  cùng hình học nhưng KHÁC ảnh / khác checkpoint / khác config / khác device
  ⇒ khóa khác, KHÔNG reuse. content_key của tile đã mã hóa nội dung pixel
  (target_size + resample + raster window + padding + output_size — resolution.py).
- Value = RawDetections (polygon/score thô theo input-image space) — stage tự
  bọc thành EngineDetections per-tile khi reuse (tile_id/scale_id của tile reuse
  khác tile gốc nhưng polygon dùng chung vì nội dung pixel giống hệt).
- BOUNDED LRU: eviction entry cũ nhất khi vượt max_entries — kết quả inference
  nhẹ (metadata) nên trần cao hơn dedup pixel của TileProvider.
- IN-PROCESS ONLY: không serialize, không persist (Amendment 7); key là hash —
  không lộ nội dung ảnh.
- `from_cache` phải được ghi vào EngineDetections/benchmark — reuse không được
  che giấu công thực đã tính.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RawDetections:
    """Payload inference thô cho MỘT nội dung pixel (không mang danh tính tile)."""

    polygons: tuple            # tuple các polygon ((x, y), ...) — input space
    scores: tuple              # cùng thứ tự; float | None
    input_size: tuple          # (w, h)
    seconds: float
    warnings: tuple = ()


class InferenceCache:
    """LRU bounded của RawDetections. Thread-safety không cần (pipeline tuần tự)."""

    def __init__(self, max_entries: int = 16):
        if max_entries < 0:
            raise ValueError(f"max_entries phải >= 0, nhận {max_entries}")
        self._max = int(max_entries)
        self._data: dict[str, RawDetections] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str) -> RawDetections | None:
        if self._max == 0:
            self.misses += 1
            return None
        hit = self._data.get(key)
        if hit is None:
            self.misses += 1
            return None
        self.hits += 1
        self._data.pop(key)          # MRU: dict giữ thứ tự insertion
        self._data[key] = hit
        return hit

    def put(self, key: str, value: RawDetections) -> None:
        if self._max == 0:
            return
        self._data[key] = value
        while len(self._data) > self._max:
            del self._data[next(iter(self._data))]   # evict cũ nhất (không popitem)
            self.evictions += 1

    def stats(self) -> dict:
        return {
            "entries": len(self._data), "max_entries": self._max,
            "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
        }

    def clear(self) -> None:
        self._data.clear()