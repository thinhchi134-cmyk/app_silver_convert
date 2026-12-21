"""TileProvider — materialization tile theo yêu cầu (Phase 02, Task 6).

NGUYÊN TẮC:
- LAZY: chỉ resize/materialize khi được yêu cầu; không dựng trước toàn bộ plan.
- BOUNDED: cache đúng MỘT scale image tại một thời điểm (evict khi đổi scale);
  materialize_batch là generator — mỗi tile chỉ tồn tại một mảng tại một thời
  điểm theo ngữ nghĩa generator (caller phải giải phóng trước khi request tile
  kế tiếp). batch_size ghi vào stats theo chunk, KHÔNG pre-allocate.
- NGUYÊN VẸN: ảnh normalized gốc KHÔNG bao giờ bị mutate; scale image là bản
  resize mới; KHÔNG persist pixel ra đĩa (nhất quán Amendment 7); KHÔNG silent
  lower-res substitution — resize sai/lệch bounds ⇒ raise, không thay thế.
- TỌA ĐỘ: crop theo raster_box của TileSpec — cửa sổ nguyên TUYỆT ĐỐI trong
  không gian resized, là lần làm tròn DUY NHẤT (planner đã tính bằng
  TransformChain.export_box_raster trên box absolute); provider không làm tròn
  lần hai, không re-derive từ processing_box.
- VALIDATE TRƯỚC CẤP PHÁT: mọi kiểm tra contract (resample, target_size,
  bounds raster_box, output_size) chạy trước phép resize/crop cấp phát pixel.
- DEDUP THEO NỘI DUNG (C26): cùng content_key (tính lại từ trường thực tế) ⇒
  trả lại THAM CHIẾU mảng đã materialize (read-only), không resize/crop lại —
  ảnh nhỏ có ctx == native chỉ trả một lần tính công. Memo bounded theo số
  entry (dedup_max_entries), giữ tham chiếu chứ không copy pixel.

LỰA CHỌN DECODER (ghi rõ, không tuyên bố quá):
- Phase 02 dùng PIL: decoder JPEG/TIFF của PIL nạp TOÀN ảnh vào bộ nhớ — KHÔNG
  có region-based decoding; tài liệu này không tuyên bố ngược lại.
- `Image.draft()` có thể giảm phân giải ngay khi decode JPEG, nhưng đó là
  SILENT SUBSTITUTION độ phân giải ⇒ KHÔNG dùng trong pipeline V2.
- pyvips 3.2.0 có sẵn trong môi trường là ứng viên future (region decode);
  chưa dùng ở Phase 02.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from core.aero.imaging.resolution import RESAMPLE, ScaleSpec, TileSpec, tile_content_key
from core.aero.imaging.transforms import TransformChain

_RESAMPLE_FILTERS = {
    "lanczos": Image.Resampling.LANCZOS,
    "bilinear": Image.Resampling.BILINEAR,
    "nearest": Image.Resampling.NEAREST,
}


@dataclass(frozen=True)
class MaterializedTile:
    """Metadata của một tile đã materialize. Mảng numpy chỉ sống in-process,
    KHÔNG nằm trong contract serialize (to_dict metadata-only)."""

    tile_id: str
    scale_id: str
    shape: tuple            # (h, w, channels) thực tế của mảng
    dtype: str              # "uint8"
    seconds: float
    padded: bool
    chunk: int              # index chunk trong batch (bounded iteration)
    dedup_hit: bool = False      # True = mảng dùng lại từ dedup memo (C26)
    array: np.ndarray | None = None

    def to_dict(self) -> dict:
        return {"tile_id": self.tile_id, "scale_id": self.scale_id,
                "shape": list(self.shape), "dtype": self.dtype,
                "seconds": round(self.seconds, 6), "padded": self.padded,
                "chunk": self.chunk, "dedup_hit": self.dedup_hit}


class TileProvider:
    """Materialize tile từ MỘT ảnh normalized (EXIF đã áp dụng, mode RGB).

    Usage:
        provider = TileProvider(normalized_rgb_image)
        for mat in provider.materialize_batch(specs, scales_by_id):
            arr = mat.array          # uint8 (h, w, 3) — caller tự giải phóng
    """

    def __init__(self, image: Image.Image, max_cached_scales: int = 1,
                 materialization_time_budget_seconds: float | None = None,
                 dedup_max_entries: int = 4):
        if not isinstance(image, Image.Image):
            raise TypeError("TileProvider cần PIL Image (đã normalize EXIF, RGB)")
        if max_cached_scales < 1:
            raise ValueError(f"max_cached_scales phải >= 1, nhận {max_cached_scales}")
        if dedup_max_entries < 0:
            raise ValueError(f"dedup_max_entries phải >= 0, nhận {dedup_max_entries}")
        self._source = image                      # KHÔNG mutate
        self._max_cached = int(max_cached_scales)
        self._cache_id: str | None = None
        self._cache: Image.Image | None = None
        self._time_budget = materialization_time_budget_seconds
        self._elapsed = 0.0
        self.materialized_count = 0
        self.cache_evictions = 0
        self.scale_latencies: dict[str, float] = {}
        self.budget_exceeded = False
        # Dedup memo theo content_key (C26): mảng là THAM CHIẾU tới mảng đã trả
        # cho caller (không cấp phát pixel mới) — bounded theo số entry.
        # Mảng từ dedup hit là SHARE: caller phải coi là read-only.
        self._dedup: dict[str, MaterializedTile] = {}
        self._dedup_max = int(dedup_max_entries)
        self.dedup_hits = 0

    # --- properties -------------------------------------------------------
    @property
    def source_size(self) -> tuple[int, int]:
        return self._source.size

    @property
    def cached_scale_id(self) -> str | None:
        return self._cache_id

    # --- lazy scale preparation ---------------------------------------------
    def prepare_scale(self, scale: ScaleSpec) -> Image.Image:
        """Resize lazy theo ScaleSpec.target_size (kích thước THỰC). Cache một
        slot; đổi scale ⇒ evict (đếm eviction). Lỗi resize ⇒ raise tường minh,
        không fallback độ phân giải khác."""
        if scale.scale_id == self._cache_id and self._cache is not None:
            return self._cache
        filt = _RESAMPLE_FILTERS.get(scale.resample)
        if filt is None:
            raise ValueError(f"resample không hỗ trợ: {scale.resample}")
        tw, th = int(scale.target_size[0]), int(scale.target_size[1])
        if tw <= 0 or th <= 0:
            raise ValueError(f"target_size không hợp lệ: {scale.target_size}")
        t0 = time.perf_counter()
        if (tw, th) == self._source.size:
            # identity resize: chính xác tuyệt đối, không resample (scale native
            # luôn có target == source; resample lanczos cùng kích thước không
            # được bảo đảm bit-identical nên KHÔNG dùng)
            resized = self._source
        else:
            resized = self._source.resize((tw, th), filt)
        self.scale_latencies[scale.scale_id] = round(time.perf_counter() - t0, 6)
        if tuple(resized.size) != (tw, th):
            raise ValueError(
                f"resize scale '{scale.scale_id}' trả {resized.size}, mong đợi {(tw, th)} "
                "— không silent substitute")
        if self._cache_id is not None and self._cache_id != scale.scale_id:
            self.cache_evictions += 1
        self._cache_id = scale.scale_id
        self._cache = resized
        return resized

    # --- materialization ------------------------------------------------------
    def materialize(self, spec: TileSpec, scale: ScaleSpec) -> MaterializedTile:
        """Crop tile từ scale image theo raster_box (cửa sổ nguyên tuyệt đối —
        lần làm tròn duy nhất, do planner tính), pad nếu cần, trả mảng uint8
        in-process. Validate against output_size; lệch ⇒ raise, không substitute.

        Dedup (C26): content_key được TÍNH LẠI từ trường thực tế của spec/scale
        (không tin khóa serialize — spec bị mutate qua dataclasses.replace sẽ
        không khớp nhầm). Hit ⇒ trả mảng share (read-only) KHÔNG resize/crop —
        validate bounds của lần materialize đầu đã chạy.
        """
        t0 = time.perf_counter()
        if spec.scale_id != scale.scale_id:
            raise ValueError(f"spec.scale_id '{spec.scale_id}' != scale '{scale.scale_id}'")
        pad_px = int((spec.padding or {}).get("px", 0) or 0)
        ck = tile_content_key(scale.target_size, scale.resample,
                              tuple(int(v) for v in spec.raster_box),
                              pad_px, tuple(spec.output_size))
        ck += '|fill=' + repr((spec.padding or {}).get('fill'))
        if self._dedup and ck in self._dedup:
            hit = self._dedup.pop(ck)
            self._dedup[ck] = hit                  # MRU: dict giữ thứ tự insertion
            self.dedup_hits += 1
            self.materialized_count += 1
            self._elapsed += time.perf_counter() - t0
            return replace(hit, tile_id=spec.tile_id, scale_id=spec.scale_id,
                           seconds=0.0, dedup_hit=True)
        img = self.prepare_scale(scale)
        sw, sh = img.size
        rx0, ry0, rx1, ry1 = (int(v) for v in spec.raster_box)
        if rx0 < 0 or ry0 < 0 or rx1 > sw or ry1 > sh or rx1 <= rx0 or ry1 <= ry0:
            raise ValueError(
                f"tile '{spec.tile_id}': raster_box ({rx0},{ry0},{rx1},{ry1}) "
                f"không hợp lệ trong scale image ({sw},{sh}) — lỗi plan/coordinate, "
                "không crop im lặng")
        crop = img.crop((rx0, ry0, rx1, ry1))
        padding = spec.padding or {}
        pad = int(padding.get("px", 0) or 0)
        padded = pad > 0
        if padded:
            fill = padding.get("fill", 0)
            if fill is None:
                fill = 0
            canvas = Image.new(img.mode, (rx1 - rx0 + 2 * pad, ry1 - ry0 + 2 * pad), fill)
            canvas.paste(crop, (pad, pad))
            crop = canvas
        if crop.size != tuple(spec.output_size):
            raise ValueError(
                f"tile '{spec.tile_id}': materialized {crop.size} != output_size "
                f"{tuple(spec.output_size)} — plan sai, báo tường minh")
        arr = np.array(crop, dtype=np.uint8, copy=True)
        arr.setflags(write=False)
        seconds = time.perf_counter() - t0
        self._elapsed += seconds
        if self._time_budget is not None and self._elapsed > self._time_budget:
            self.budget_exceeded = True     # ghi nhận hợp tác, không cắt giữa chừng
        self.materialized_count += 1
        mat = MaterializedTile(
            tile_id=spec.tile_id, scale_id=spec.scale_id,
            shape=tuple(arr.shape), dtype=str(arr.dtype),
            seconds=seconds, padded=padded, chunk=-1, array=arr)
        if self._dedup_max > 0:
            self._dedup[ck] = mat           # memo giữ THAM CHIẾU, không copy
            while len(self._dedup) > self._dedup_max:
                del self._dedup[next(iter(self._dedup))]   # evict entry cũ nhất
        return mat

    def materialize_batch(self, specs, scales_by_id: dict, batch_size: int = 4):
        """Generator materialize từng tile; chunk = chỉ số batch bounded.

        Bounded theo nghĩa: không bao giờ trả về danh sách mảng cùng lúc —
        caller giữ tối đa một mảng sống tại một thời điểm (ngữ nghĩa generator).
        """
        if batch_size < 1:
            raise ValueError(f"batch_size phải >= 1, nhận {batch_size}")
        for i, spec in enumerate(specs):
            scale = scales_by_id.get(spec.scale_id)
            if scale is None:
                raise ValueError(f"spec '{spec.tile_id}': không tìm thấy scale "
                                 f"'{spec.scale_id}' trong plan")
            mat = self.materialize(spec, scale)
            yield replace(mat, chunk=i // batch_size)

    def stats(self) -> dict:
        return {
            "materialized_count": self.materialized_count,
            "cache_evictions": self.cache_evictions,
            "cached_scale_id": self._cache_id,
            "scale_latencies_seconds": dict(self.scale_latencies),
            "materialization_seconds": round(self._elapsed, 6),
            "time_budget_seconds": self._time_budget,
            "time_budget_exceeded": self.budget_exceeded,
            "dedup_hits": self.dedup_hits,
            "dedup_entries": len(self._dedup),
            "dedup_max_entries": self._dedup_max,
        }

    def close(self) -> None:
        """Giải phóng scale cache + dedup memo (ảnh gốc vẫn do caller quản lý)."""
        self._cache = None
        self._cache_id = None
        self._dedup.clear()
