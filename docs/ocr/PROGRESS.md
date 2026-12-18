> 18/12/2026 authorization update: **Primary Detection Completed ? Secondary Detectors Pending.**
> Phase 03 approved subject to preflight; Phase 04 authorized. Historical evidence below is retained.
> Preflight fixes and verification: `PHASE03_PREFLIGHT.md`. Phase 05 remains NOT_STARTED.

# AERO OCR V2 — Progress

Cập nhật: 18/12/2026 (Phase 01 ĐÃ DUYỆT; Phase 02 ĐÃ DUYỆT — C27; Phase 03
Multi-Model Detection: **code + tests + benchmark primary HOÀN THÀNH, chờ
review người dùng** — secondary CRAFT/DBNet++ không feasible offline, cần
A4/A5) ·
Branch `feature/ocr-v2` (HEAD `8565bb3`, làm việc chưa commit trên `core/aero/`,
`tools/`, `tests/`, `docs/ocr/`).

## Trạng thái các công việc nền đã hoàn thành (trước khi vào roadmap 00–11)

| Công việc | Trạng thái | Bằng chứng |
|---|---|---|
| Phase 00A — Audit OCR legacy | HOÀN THÀNH | `docs/ocr/LEGACY_OCR_AUDIT.md` (D1–D17, seam §7, reuse §5) |
| Phase 00B — Benchmark harness | HOÀN THÀNH | `tools/bench_ocr.py` v00b-3; 215/215 tests OK |
| Phase 00B.2 — Verification harness | HOÀN THÀNH | `docs/ocr/BENCH_VERIFICATION_00B2.md`; sanity-20 run |
| Phase 00B.3 — Legacy baseline artifacts + báo cáo | HOÀN THÀNH | `docs/ocr/LEGACY_BASELINE.md`, `OUTPUT_PROVENANCE.md`, `ANNOTATION_FORMAT.md`; sanity-20 refreshed (6 empty items phân tích, 20 GT drafts, empty-first) |
| Phase 00C — Master spec | HOÀN THÀNH — **ĐÃ DUYỆT 18/12/2026 kèm 7 amendments (C15–C21)** | `MASTER_SPEC.md`, `ARCHITECTURE.md`, `DEVELOPMENT_RULES.md`, `DECISION_LOG.md`, `PROGRESS.md` |

Lưu ý: theo Amendment 1 (C15), Phase 00 là **chuẩn bị tài liệu** — không có
task triển khai 00D/00E; phase triển khai đầu tiên của roadmap là Phase 01.

## Trạng thái roadmap Phase 00–11

| Phase | Tên | Trạng thái | Blocker |
|---|---|---|---|
| 00 | PREPARATION (spec + amendments) | HOÀN THÀNH — spec đã duyệt (A1) | — |
| 01 | Minimal Foundation + Image Intelligence | HOÀN THÀNH — **ĐÃ DUYỆT 18/12/2026** (C24) | SigLIP trì hoãn (C22); deps approval vẫn chờ (A4) |
| 02 | Adaptive Resolution | **HOÀN THÀNH — ĐÃ DUYỆT 18/12/2026** (C26 provisional + C27 duyệt đóng; review fixes đã acceptance) | — |
| 03 | Multi-Model Detection | **PRIMARY HOÀN THÀNH — chờ review** (C28/C29; secondary pending A4/A5) | Secondary detector không feasible offline (P2/P3) + deps approval (A4/A5) |
| 04 | Detection Arbitration | NOT_STARTED | Phase 02–03 |
| 05 | Text Region Reconstruction | NOT_STARTED | Phase 02–04 |
| 06 | Adaptive Region Preprocessing | NOT_STARTED | Phase 01/02/05 |
| 07 | Multi-Engine Recognition | NOT_STARTED | Phase 01–06; calibration cần GT (A3); VietOCR/TrOCR/PARSeq cần quyết định (P4/P5) |
| 08 | Text Quality & Semantic Verification | NOT_STARTED | Phase 07; ownership LLM repair chưa chốt (O3) |
| 09 | Occlusion & Missing Text Analysis | NOT_STARTED | Phase 03/05/06/07/08 |
| 10 | Global Controller & Layout | NOT_STARTED | Phase 01–09; câu hỏi multi-column corpus (O4) |
| 11 | Integration & Production | NOT_STARTED | Phase 00–10; A/B full-corpus cần baseline legs chạy trước (A2); guard-hook touchpoint cần duyệt (A6/O11) |

## Bằng chứng Phase 01 (đã duyệt 18/12/2026 — C24)

- Code: `core/aero/` — `types.py` (contracts + coordinate convention),
  `geometry.py` (CoordinateMapper exact-nguyên, EXIF orientation 1–8),
  `budgets.py`, `evidence.py` (metadata-only, Amendment 7),
  `metrics.py` (numpy-only, method versions + limitations), `loader.py`
  (EMF→NOT_APPLICABLE, bomb guard không nâng limit, white-composite alpha,
  multi-frame warning), `stages.py` (geometry/global/local/hints),
  `controller.py` (stage có thứ tự, budget, siglip deferred event);
  CLI `tools/aero_profile.py` (`profile`, `manifest`).
- Tests: 282/282 OK (215 legacy giữ nguyên + 67 mới: `tests/test_aero_foundation.py`,
  `tests/test_aero_loader.py`, `tests/test_aero_controller.py`) — gồm đối chiếu
  EXIF-orientation 8 chiều với `ImageOps.exif_transpose` làm ground truth,
  file-preservation, bomb guard, bounded sampling, isolation legacy↔AERO.
- Sanity-20 raster profiling: `data/benchmarks/phase01-sanity20/` (mới, ngoài
  Git; artifact `sanity-20/` cũ không bị sửa) — 15 success + 5 not_applicable
  (EMF), 0 failed, 20/20 sha256 khớp manifest; report.json + 20 profile JSON.
  Phân phối: blur 18.1–34614, noise 0–10.4, brightness 72.4–249.9, contrast
  std 29.1–86.9, ink 0.005–0.61; latency median tổng 0.46s/ảnh.
- Không có claim độ chính xác OCR; không threshold phân loại được bịa (Task 4/6).

## Bằng chứng Phase 02 (provisionally duyệt — review fixes C26 đã xong)

- Code (mới, không sửa hành vi Phase 01/legacy):
  - `core/aero/transforms.py` — `TransformChain` affine float64 compose được;
    quy ước pixel-edge liên tục, bbox half-open; EXIF orientation 1–8 là ma trận
    nguyên exact, **đã test nhất quán với `CoordinateMapper` Phase 01 tại tâm
    pixel** (cả 8 chiều); làm tròn duy nhất tại `export_box_raster`
    (floor/ceil, superset, slack ≤ 1px/cạnh).
  - `core/aero/resolution.py` — contracts (`ScaleSpec`, `TileReference`,
    `TileSpec` (kèm `content_key`), `CoverageReport`, `ResolutionBudget`,
    `ResolutionPlan`, `PlanResult`; version `aero-resolution-02`), lưới tile
    tất định row-major (clamp edge chỉ khi cần, không tile trùng/zero-area),
    planner geometry-deterministic. Ngân sách phân loại **HARD vs ADVISORY**
    (`BUDGET_ENFORCEMENT`, C26): hard = `max_scales`, `max_tiles_per_scale`,
    `max_pixels_per_tile`, `max_materialized_batch`; advisory =
    `max_total_planned_pixels`, time budgets (cooperative). Hard budget không
    bao giờ vượt âm thầm — hành động tuân thủ xác định ghi vào
    `degradation.actions` (mỗi action mang tag `enforcement`): `max_pixels_per_tile`
    → thu tile_size; `max_scales` → giữ native > context > experimental (không
    bao giờ bỏ native); `max_tiles_per_scale` → **tăng tile_size tất định
    (bước 1px)** giữ coverage + native (hết mâu thuẫn context-only, C26);
    hai hard budget không đồng thời thỏa → FAILED `plan_infeasible` tường
    minh. Advisory vượt → ghi tường minh, không cắt tile. Quality CHỈ ghi
    `quality_context` (chưa calibration → không routing); không reject ảnh vì
    hint yếu. `legacy_geometry` = cờ neo tham chiếu, `validated_optimal=False`.
    `raster_box` được **clamp về biên target** trong planner (fix C26: float64
    composition từng đẩy `ceil()` 1px vượt biên — brotex @0.5 x1=5253>5252).
    `execution_order(plan, grouped=True)` = thứ tự materialization đề xuất
    (block liên tục theo scale; controller vẫn tự do lập lịch).
  - `core/aero/coverage.py` — validate coverage **slab-interval** (không dựng
    mask full-res): khe hở hợp nhất thành rect, `coverage_fraction`,
    overlap_stats, đếm edge/padded/zero-area/invalid-bounds; phân biệt
    geometric coverage vs effective-resolution coverage trong note. Invariant:
    `fully_covered` đòi hỏi cả khe hở rỗng LẪN diện tích phủ ≈ 1.0.
  - `core/aero/tile_provider.py` — materialization LAZY + BOUNDED: cache đúng
    1 scale image (evict khi đổi scale), generator batch, crop theo
    `raster_box` (cửa sổ nguyên tuyệt đối — lần làm tròn duy nhất, planner
    tính), validate `output_size`, ảnh gốc không mutate, không persist pixel,
    không silent lower-res substitution (resize/resample lỗi → raise). Scale
    native dùng **identity resize** (target == source): crop bit-exact và
    không cấp phát bản resize 62MP thứ hai. **Dedup theo nội dung (C26)**:
    content_key tính lại từ trường thực tế; hit → trả THAM CHIẾU mảng đã
    materialize (read-only, `dedup_hit=True`), không resize/crop lại; memo
    bounded (`dedup_max_entries=4`). Mọi validate chạy trước cấp phát pixel.
  - `core/aero/controller.py` — thêm `plan_image` / `plan_from_outcome`
    (load → quality context → plan); `profile_image` giữ nguyên.
  - `core/aero/types.py` — `AeroConfig` thêm field Phase 02 (tile_size=2400,
    tile_overlap=240, tile_padding=0, context_enabled, context_max_side=1600,
    multiscale=False, experimental_scales=(0.5,), max_scales=2,
    max_tiles_per_scale=64, max_pixels_per_tile/max_total_planned_pixels=None,
    materialization_batch_size=4); defaults = neo legacy, kill-switch vẫn False.
  - CLI `tools/aero_profile.py` — thêm `plan`, `plan-manifest` (verify sha,
    `--materialize K`), `coords-diagnose` (chain fwd/inv ≤ 1e-6, raster
    ⊇ continuous, mapper round-trip = 0, bounds), `tile-bench` (kèm
    `--order grouped|roundrobin`, mặc định grouped — C26); `profile`/
    `manifest` giữ nguyên tương thích Phase 01.
- Tests: **381/381 OK** (215 legacy + 67 Phase 01 giữ nguyên + 99 Phase 02:
  `tests/test_aero_transforms.py`, `tests/test_aero_resolution.py`,
  `tests/test_aero_tile_provider.py`) — gồm randomized geometry fixed-seed,
  budget degradation (hard tuân thủ + advisory ghi tường minh + infeasible
  FAILED), coverage known-gap/merge/invalid, crop bit-exact, padding fill,
  lazy batch, dedup content_key (share array, bounded memo, disable),
  validate-trước-cấp-phát (mock resize), grouped-order eviction, clamp raster
  theo biên target (regression brotex @0.5), CLI Phase 02.
- Benchmark planning: `data/benchmarks/phase02-sanity20/` (mới, ngoài Git;
  artifact Phase 01/legacy không bị sửa) — sanity-20, 20/20 sha khớp manifest;
  **regenerate sau fix C26** (số liệu dưới là từ code sau fix):
  - `legacy-reference/` (2400/240, ctx+native): 15 success + 5 not_applicable
    (EMF), 0 failed; 56 tile, 203,702,736 planned px, ~611 MB ước tính buffer;
    coverage 100% mọi scale; plan latency median 0.149s / max 0.651s;
    materialization median 16.2 ms/tile, max 0.28s.
  - `experimental-multiscale/` (+0.5, max_scales=3): 15 success + 5
    not_applicable, 0 failed; 97 tile, 250,295,378 px (−3,600 px so với
    trước fix clamp, đúng dự đoán ≤1px/tile biên), ~751 MB; coverage 100%;
    latency median 0.145s / max 0.621s; materialize median 12.1 ms/tile.
  - `comparison.json` (phase02-compare-2): hợp nhất 2 config + coords +
    tile-bench + identical-tile check.
  - Coordinate validation (chạy lại sau C26, `review-checks/`): 49 tile
    (brotex 62MP legacy 16 + experimental 31, sd_opt2 tif 2) — **0 lỗi**
    (chain fwd/inv, raster slack ≤1px, mapper round-trip=0, bounds).
  - tile-bench brotex 62MP experimental (`review-checks/`): **grouped
    evictions=2** (= số scale − 1, block liên tục) vs **roundrobin
    evictions=11**; 12 tile, RSS 277.1→353.0 MB (cache ctx 4.3MB + exp
    46.5MB + mảng tile), peak_wset ~521 MB; ctx resize ~0.26s, native ~0
    (identity), exp ~0.48s.
- Review C26 (8 yêu cầu, kết quả đo thật trong `review-checks/`):
  1. Hard/advisory budgets + tag `enforcement` — test
     `test_budget_enforcement_classification_in_plan`,
     `test_budget_hard_infeasible_failed`.
  2. Hết mâu thuẫn native/context-only — test
     `test_budget_max_tiles_hard_compliance_keeps_native` (5000×3000,
     budget=2 → tile_size 2400→3000, giữ ctx+native, coverage 100%).
  3. Identical ctx/native tiles: `identical-tiles-logo-cotec.json` —
     content_key trùng (`186x126|lanczos|0,0,186,126|0|186x126`), metadata
     cả hai tile giữ nguyên trong plan, array share (`arrays_shared=true`,
     `dedup_hit=true` cho tile thứ hai).
  4. Grouped order: eviction 11→2 (số đo ở trên) + test
     `test_grouped_order_reduces_cache_evictions`.
  5. Validate trước cấp phát: test
     `test_validation_raises_before_resize_allocation`,
     `test_native_identity_skips_resize_allocation`,
     `test_scale_cache_reused_without_reallocation` (mock resize).
  6. +16 regression tests → 381/381.
  7. Suite đầy đủ: `python -m unittest discover -s tests` → 381/381 OK (~8s).
  8. Bug thật tìm thấy khi verify: raster clamp @0.5 (fix trong planner +
     test `test_raster_box_clamped_within_scale_target`); artifacts
     regenerate đồng bộ.
- Hạn chế đã ghi nhận: PIL decoder nạp toàn ảnh (không region-decode; không
  tuyên bố ngược lại); `Image.draft()` không dùng (silent substitution);
  single-slot cache vẫn evict khi xen kẽ scale — grouped order là mặc định
  để tránh (round-robin chỉ còn là chế độ đối chứng); dedup memo giữ THAM
  CHIẾU mảng đã trả cho caller (caller phải coi là read-only); pyvips
  là ứng viên future; multiscale là thực nghiệm chưa validate; coverage hình
   học ở context scale không chứng minh chữ nhỏ còn phân biệt được; không
   claim độ chính xác OCR.

## Bằng chứng Phase 03 — primary (chờ review; C28/C29)

- Code mới (chưa commit): `core/aero/detection.py` (contracts: `DetectionCandidate`
  accepted/rejected + `rejection_reason`, `DetectionBudget` hard/advisory,
  `DetectionExecutionReport`, `DetectionResult`, `detection_cache_key` 6 chiều),
  `core/aero/detectors.py` (ABC + registry + structured errors),
  `core/aero/det_paddle_ppocr.py` (`PaddlePPDetAdapter`, lazy import,
  pre-check checkpoint cache, không tự download), `core/aero/detect_stage.py`
  (`run_detection`: plan→adapter→cache→budget→candidates, không exception
  thoát stage), `core/aero/inference_cache.py` (LRU bounded),
  `core/aero/residual.py` (residual foundation: boundary/unprocessed/ctx-diff/
  score-proxy; escalation_requests luôn rỗng — defer Phase 04),
  `tools/aero_detect.py` (CLI `detect` + `detect-manifest` 4 modes).
- Tests: **446/446 OK** (~19s) — 5 file mới `tests/test_aero_detection.py`,
  `test_aero_detectors.py`, `test_aero_detect_stage.py`, `test_aero_residual.py`,
  `test_aero_paddle_integration.py` (skipUnless paddle + checkpoint; chạy thật
  CPU/GPU); `test_aero_controller.py::IsolationTests` đổi sang AST policy (C29).
- Benchmark sanity-20 (manifest cũ, 20 mục × 4 modes, fresh cache mỗi mode,
  artifacts `data/benchmarks/phase03-sanity20/report.json` + `mode_*/` — gitignore,
  không đụng artifacts phase cũ; total 183.2s GPU):
  - 15 raster success / 5 EMF not_applicable (riêng biệt, đúng spec).
  - Accepted candidates ctx_only=100, native=172, ctx_native=272,
    multiscale=272; 0 rejected toàn corpus.
  - Legacy rows (đọc read-only từ `data/benchmarks/sanity-20/run/per_image.jsonl`,
    chỉ là quantity proxy, KHÔNG phải accuracy): brotex.jpg legacy 0 rows vs
    detection native 10 (legacy mù với drawing 3D mật độ cao); wp_20140809_027
    legacy 14 vs native 86 vs ctx_native 130; 3 ảnh empty-output khớp legacy 0.
  - **multiscale (exp 0.5) +0 candidates trên sanity-20** — ghi nhận trung thực,
    không kết luận suy rộng; default vẫn tắt.
  - Cache dedup ctx_native: 7 hits (ctx==native ảnh nhỏ, đúng thiết kế C26).
  - GPU alloc max 179.8MB (dưới xa budget 8GB); native latency median 2.08s /
    max 25.7s (brotex); RSS/event counts ghi trong report.json.
  - precision/recall/F1 = null (chưa có GT — A3); disclaimer trong report.json.
- Hạn chế đã ghi nhận: `raw_access:"engine-filtered"` (O10, C28); CUDNN mismatch
  (paddle build 9.9 vs machine 9.5 — chỉ warning, inference OK); PIL bị ignore;
  score từ engine chỉ là engine confidence chưa calibration (C7);
  boundary-flag là hình học 1px không phải chất lượng detection;
  multiscale chưa validate; secondary detectors chưa chạy (P2/P3 → A4/A5).

## Blocker tổng (thứ tự phụ thuộc)

1. **Duyệt spec** (A1) — mở mọi việc sau.
2. **Baseline legs chưa chạy** (A2): CPU full-corpus (leg chính, ước tính hàng
   chục giờ — OCR CPU chậm ~100× GPU) và GPU leg; V2 A/B không được so với số
   chưa chạy.
3. **GT chưa có** (A3): sanity-20 có 20 drafts (6 empty-output ưu tiên) nhưng
   chưa người gán nhãn → accuracy null; calibration (P12) và leg evaluate bị
   chặn.
4. **Dependency approvals** (A4/A5): transformers, onnxruntime, CUDA torch,
   checkpoints mới — từng cái, không cài trong lúc spec.
5. **Câu hỏi mở ảnh hưởng thiết kế**: O1 (public rec API), O10 (public det
   access), O3 (LLM repair ownership), O4 (layout investment), O7 (VRAM
   budget đo thật).

## Việc kế tiếp

1. ~~Người duyệt đóng Phase 02~~ — **ĐÃ DUYỆT 18/12/2026 (C27)**. **Phase 03
   primary đã triển khai xong (C28/C29): code + 446/446 tests + benchmark
   sanity-20 4 modes; ĐANG CHỜ REVIEW NGƯỜI DÙNG** — không tự commit, không tự
   chuyển Phase 04. Secondary (CRAFT/DBNet++) không feasible offline (Task 8
   evidence) → cần approval A4/A5 trước khi làm tiếp.
2. Song song: xin phê duyệt A2 để chạy baseline legs; A3 để bắt đầu GT
   annotation (quy trình ANNOTATION_FORMAT §5, drafts đã sẵn) — GT sẽ mở khóa
   precision/recall/F1 thật cho detection Phase 03.
3. ~~Probe kỹ thuật O1/O10~~ — **O10 đã trả lời bằng probe (C28)**: không có
   raw map; O1 (public rec API) vẫn mở cho Phase 07, probe tương tự khi cần.
4. SigLIP (O12/C22): chỉ khi có approval deps (A4) — không tự cài.
5. Calibration tile geometry (P16 mở rộng): cần GT + corpus lớn hơn để so
   2400/240 với phương án khác bằng số đo OCR thật — Phase 02 chỉ lập kế
   hoạch, chưa validate độ tối ưu.

## Quy ước cập nhật

- Mọi thay đổi trạng thái trong file này đi cùng thay đổi code/tài liệu tương
  ứng (rules 7.3).
- Không đánh dấu phase hoàn thành khi acceptance criteria chưa chạy thật
  (rules 7.2).