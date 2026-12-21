# AERO OCR V2 — Progress

18/12/2026. Phase 07 ĐÃ DUYỆT. Phase 08 (Text Quality & Semantic
Verification) implemented — phạm vi tối thiểu: gates lexical/unicode/
protection/vote, KHÔNG LLM, `verified` chỉ từ cross-engine re-read;
chờ operator review. Phase 09 (Occlusion & Missing Text Analysis)
implemented — recovery tối thiểu bounded: phân loại gap (clipping/occlusion/
blur/omission), retry variant+local redetection, budget cứng, KHÔNG LLM,
KHÔNG sinh text; chờ operator review. Phase 10 (Global Controller & Layout)
implemented — `run_ocr` hợp nhất Phase 01–09 sau state machine tường minh,
global HARD budgets, cancel/timeout tại stage boundary, bảo vệ text verified,
layout/reading order hình học UNCALIBRATED; chờ operator review.
Earlier results are recorded in the [Phase 05 report](PHASE05_REPORT.md).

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
| 03 | Multi-Model Detection | Primary Detection Completed — Secondary Detectors Pending | A4/A5 |
| 04 | Detection Arbitration | APPROVED | 1f2c181 |
| 05 | Text Region Reconstruction | IMPLEMENTED, 491 tests passed | Human review |
| 06 | Adaptive Region Preprocessing | IMPLEMENTED, PRE-18 and crop memory handling revised | Operator re-verification pending |
| 07 | Multi-Engine Recognition | IMPLEMENTED — **ĐÃ DUYỆT 18/12/2026** (C33); 80 tests passed; benchmark sanity-20 operator báo "ổn" | Calibration cần GT (A3); VietOCR pending (P4/P5, A4) |
| 08 | Text Quality & Semantic Verification | IMPLEMENTED (tối thiểu, không LLM), 64 tests passed; chờ review | Human review; LLM semantic gate hoãn (O3); calibration cần GT (A3) |
| 09 | Occlusion & Missing Text Analysis | IMPLEMENTED (tối thiểu, bounded, không LLM), 50 tests passed; chờ review | Human review; LLM semantic gate hoãn (O3); GT/calibration (A3) |
| 10 | Global Controller & Layout | IMPLEMENTED (tối thiểu, không LLM), 65 tests mới (suite 267/267); chờ review | Human review; layout calibration (P12/O4); GT (A3); LLM gate (O3) |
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

## Phase 03 historical evidence (approved, C30)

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

## Bằng chứng Phase 07 (implemented 18/12/2026, chờ operator verify — C33)

- Code (mới, chỉ reuse contract Phase 05/06, không sửa legacy `core/ocr`):
  - `core/aero/textutil.py` — `fold` (port `_base` của
    `correction_rules`: NFD + Đ→D, giữ hoa/thường, 'đ' nguyên),
    `folded_distance` (tương thích legacy, chi phí 0.25/px khác dấu),
    `skeleton_distance` (Levenshtein unit-cost trên folded text — dùng cho
    agreement/vs_best vì `folded_distance` không bao giờ ra 0 cho cùng
    skeleton), `cer`, `wer`, `gt_metrics` (cổng verified-GT).
  - `core/aero/recognition.py` — contracts: `RawRecText`, `RecModelCard`,
    `rec_cache_key` (6 chiều), `RecognitionBudget` + enforcement cứng
    (max_regions/max_inference_calls/max_engine_calls_per_region) & advisory
    (thời gian), `RecognitionOptions` (3 policy), `RecCandidate` (spec §3,
    `confidence_calibrated=None`), `RegionSummary`, `RecExecutionReport`,
    `collect_calibration_pairs` (provisional exact-match, cổng verified).
  - `core/aero/rec_adapters.py` — `RecAdapter` ABC (available/initialize/
    recognize_batch/run_batch/close), `RecInput` (uint8 HxWx3, từ chối PIL),
    registry tạo lazy; lỗi adapter phân loại `RecInitError`/
    `RecInferenceError`/`UnsupportedRecInputError`.
  - `core/aero/rec_paddle.py` — `PaddleRecAdapter` quanh
    `paddleocr.TextRecognition` (O1 đã trả lời bằng probe): pre-check
    checkpoint trong `~/.paddlex/official_models`, không download; batch
    validation; score non-finite → None; lazy import torch/paddle.
  - `core/aero/rec_tesseract.py` — `TesseractRecAdapter` port mỏng của
    find_tesseract + tsv CLI (KHÔNG import `core.ocr` — isolation C29);
    mặc định `languages="vie+eng"`, psm=7, `minimum=0.0` (không lọc im lặng,
    khác legacy 0.65), timeout 60s.
  - `core/aero/rec_stage.py` — `recognize_regions(preprocess_result, ...)`:
    engine pool có availability check + lazy init; ladder theo policy
    (primary_only / adaptive: retry variant + fallback / bounded_compare);
    `InferenceCache` reuse theo rec key (cache hit không tốn
    max_inference_calls); rung empty-text KHÔNG tạo candidate (chỉ event +
    reason, ladder tiếp tục); cắt budget giữa region → `budget_skipped`;
    agreement greedy cluster theo `skeleton_distance ≤ threshold` (default 0.0),
    `vs_best` alignment, xếp hạng consensus trung tính (RANKING_FORMULA),
    state success/partial/failed/not_applicable; adapter inject không bị
    stage close.
  - `tools/aero_rec_vietocr.py` — plug-in VietOCR NGOÀI `core/aero`
    (isolation cấm import `vietocr` trong aero), weights qua
    `SILVER_VIETOCR_WEIGHTS`, mặc định OFF (chờ P4/P5 + A4).
  - `tools/aero_recognize.py` — CLI: `recognize`, `recognize-replay`
    (JSON Phase 05 + `--source`), `recognize-manifest` (3 policy mode,
    detect+preprocess 1 lần/entry, cache mới theo mode, out-dir mặc định
    `data/benchmarks/phase07-sanity20`, CER/WER null khi chưa có GT).
  - `core/aero/controller.py` — thêm `detect_and_recognize(...)` (không sửa
    hàm cũ).
- Tests: 80/80 OK — 66 unit (`tests/test_aero_textutil.py`,
  `test_aero_recognition.py`, `test_aero_rec_adapters.py`,
  `test_aero_rec_stage.py`: mock engines, policy/budget/cache/agreement,
  đối chiếu 400 mẫu ngẫu nhiên `folded_distance` vs
  `correction_rules.distance`), 11 real-engine (`test_aero_paddle_rec_integration.py`
  7 + `test_aero_tesseract_rec_integration.py` 4), 3 isolation
  (`test_aero_controller.IsolationTests` — PADDLE_ALLOWLIST thêm
  `rec_paddle.py` cùng chính sách lazy-wrapper Phase 03).
- Probe O1 (18/12/2026): `paddleocr.TextRecognition` là public rec-only API;
  keys `rec_text`/`rec_score`; nhận list ndarray uint8 RGB (batch n=2 → 2
  results); PIL bị ignore im lặng; checkpoint cache sẵn
  `latin_PP-OCRv5_mobile_rec` (init ~8s CPU) và `PP-OCRv5_server_rec`
  (~3.2s).latin mobile rec có thể trả text VIẾT HOA ("KET CAU" cho input
  " Ket Cau ") — stage giữ nguyên văn output engine.
- Smoke CLI end-to-end (ảnh tổng hợp, engine thật): 4/4 region recognized,
  4 candidates (2 text uniq × 2 region detect trùng), raw conf ~0.987/0.998,
  `confidence_calibrated=null`, engines pool paddle_rec(gpu:0)+tesseract_rec(cpu),
  infer 0.21s, state success.
- Benchmark sanity-20 (operator chạy 18/12/2026, GPU, 3 mode độc lập,
  artifact `data/benchmarks/phase07-sanity20/`):
  - `primary_only`: 112.2s; success 7 / partial 5 / failed 3 / n.a. 5;
    245/273 region recognized, 245 candidates, infer 2.1s.
  - `adaptive`: **98.4s (nhanh nhất)**; success 10 / partial 2 / failed 3 /
    n.a. 5; 269/273 recognized, 269 candidates, infer 3.8s — variant retry
    (deskew) phục hồi 4 region ở `ban do hien trang.jpg` (68→84/84) và 1
    region ở `brotex.jpg` so với primary_only.
  - `bounded_compare`: 142.9s; success 9 / partial 3 / failed 3 / n.a. 5;
    264/273 recognized, **486 candidates** (2 engine/region), **19 agreement
    groups** (skeleton_distance ≤ 0), infer 49.9s.
  - 3 failed (`dsc_8674`, `img0017a`, `dsc_1662` — ảnh hiện trường): event
    `recognition_no_input`, detect 0 region — hành vi detection Phase 03/06,
    không phải lỗi recognition; 5 not_applicable: file EMF (đúng thiết kế);
    `dsc_1641` 2 region unreadable cả 3 mode (cả engine trả text rỗng).
  - Observations: cache hits 47 (primary/adaptive) / 64 (bounded) từ region
    detect trùng; wall-time chênh giữa các mode một phần do detection chạy
    chung 1 lần/entry nên chỉ infer+fallback là khác nhau.
- Hạn chế: chưa calibration (A3) nên mọi `confidence_calibrated=null` và
  CER/WER null; VietOCR mặc định OFF; Tesseract nhiều dòng cần warning
  (`multiple_lines`); agreement threshold=0.0 là conservative chưa validate
  bằng GT; **`bounded_compare` không retry variant** (chỉ so engine trên
  variant gốc — `rec_stage.ladder_for`) nên recognized có thể thấp hơn
  `adaptive` (264 vs 269): đây là hệ quả thiết kế của chế độ so sánh, nếu
  cần bounded+retry phải mở rộng ladder (quyết định sau, chưa sửa).

## Bằng chứng Phase 08 (implemented 18/12/2026, chờ operator review — C34)

Phạm vi operator giao: subsystem verification TỐI THIỂU, không LLM, không
deps mới, không confidence fabrication, không sửa legacy, không kích hoạt
production, không làm Phase 09.

- Code (mới; chỉ đọc RecognitionResult Phase 07 — raw text bất biến):
  - `core/aero/verify_gates.py` — PORT THUẦN của các gate legacy (isolation
    C29 — không import `core.ocr`/`core.processing`/`core.ai`; parity đối
    chiếu bằng test): `fold`/`marked`/`subsequence`/`check_diacritic`/
    `check_fill`/`check_fill_word`/`plausible` (ocr_diacritic),
    `plain_text`/`detect_language`/`supports_change` (hybrid_review),
    `technical_match`/`weighted_distance`/`closest`/`suggestions` + regex
    bảo vệ `_SYMBOLS/_UNIT/_LABEL/_VARIABLE/_FORMULA/_WORD`
    (correction_rules), `plain_word`/`invariant`/`has_mark`/`match_case`
    (ensemble), snapshot TERMS (ensemble 26 + drawing 8) và `_PLAIN_ONLY`
    là DATA constants. Mới: `nfc_info`, `suspicious_characters`
    (control/U+FFFD/zero-width/bidi), `garbage_flags` (alnum ratio,
    no-vowel, abnormal length — chỉ để review, không drop),
    `protected_spans` (dimension/unit/formula/identifier/label/variable/
    symbol/digits/proper_noun; digit-run lồng trong dimension/unit bị bỏ),
    `protected_values_preserved` (bảo toàn NGUYÊN VĂN — x≠X là đụng),
    `classify_text_type` (chỉ phân loại), `load_terms` (đọc
    `correction_dictionary.json` bằng path — 80 terms + 28
    verified_exceptions; known_good = tokens TERMS drawing + giá trị
    exceptions, tương tự `_KNOWN_GOOD` legacy), `vote_candidates` (port tối
    thiểu `merge_line`: không dictionary_fix bên trong, nhận khi có support
    cross_engine/tesseract; phiếu CHỈ sinh proposal, không bao giờ verified).
  - `core/aero/verification.py` — contracts: `VerifyOptions` (llm_calls ép
    0), `Evidence` (kind reread_crop/vote/dictionary/protected_token/
    unicode; strength image/corroboration/heuristic), `CorrectionProposal`
    (before/proposed_text/gate/state_after verified|inferred|review_required),
    `CandidateVerification` (status verified|inferred|unresolved + flags +
    protected spans), `VerificationReport`/`VerificationResult`
    (deterministic, không timestamp), `proposal_id` (sha256 nội dung),
    `VERIFY_VERSION="aero-recognition-verify-08"`.
  - `core/aero/verify_stage.py` — `verify_regions(recognition_result,
    options, reread=None, buffers=None, adapters=None)`: nhận object hoặc
    dict payload (replay); gates per candidate (NFC, suspicious, garbage,
    protected spans, dictionary cùng-skeleton, conflict + vote); re-read
    cross-engine trên chính buffer variant là NGUỒN EVIDENCE DUY NHẤT cho
    `verified` (match nguyên văn, hoặc sửa passes check_diacritic/check_fill
    + protected values còn nguyên); protected bị đụng kể cả khi có bằng ảnh
    → hạ `review_required` (bài học CUÓN/CUỐN); conflict/garbage/
    reread-bị-từ-chối/không-evidence → `unresolved`; raw text bất biến
    (deepcopy test), không sinh text cho kết quả rỗng, output deterministic.
  - `core/aero/controller.py` — thêm `detect_and_verify(...)` (không sửa hàm
    cũ; re-read mặc định dùng buffer Phase 06 + adapter pool, engine KHÁC
    engine đã nhận dạng; production routing vẫn tắt — AERO_ENABLED=False).
  - `tools/aero_verify.py` — CLI: `verify <image>` (full flow + re-read ảnh
    thật) và `verify-replay <phase07.json>` (metadata-only, không pixel →
    không bao giờ verified, event `reread_unavailable`); `llm_calls` ép 0.
- Tests: 64/64 OK mới — 41 gates
  (`tests/test_aero_verify_gates.py`: PARITY đối chiếu trực tiếp với legacy
  trên ~45 chuỗi × ~45 chuỗi cho mọi gate — check_diacritic/check_fill/
  check_fill_word/fold/marked/subsequence/plausible/_plain/_language/
  _supports_change/technical_match/distance/closest/suggestions/plain_word/
  _invariant/_similarity/_has_mark/_match_case; regex pattern so sánh
  nguyên văn; snapshot TERMS/`_PLAIN_ONLY`/drawing TERMS so tập; plus
  feature mới nfc/garbage/suspicious/protected_spans/load_terms/vote) +
  23 stage (`tests/test_aero_verify_stage.py`: verified CHỈ từ reread;
  no-reread → unresolved; agreement/dictionary tối đa inferred; conflict →
  unresolved + vote review_required; protected-đụng-hạ-level kể cả khi có
  ảnh; reread gate từ chối → unresolved; NFC → inferred proposal; garbage/
  suspicious → unresolved; llm ép 0; input bất biến; deterministic;
  object input RecCandidate thật; CLI verify-replay; **propagation state**:
  upstream `failed` → `failed` (rc=1, event ERROR) không bị che thành
  `not_applicable`, upstream `not_applicable`/`partial`-0-candidate →
  `not_applicable`). Tổng 130 unit OK (66 Phase 07 + 64 Phase 08) + 3
  isolation (không sửa code/logic Phase 07).
- Fix trong lúc review (18/12/2026): `verify_regions` trước đây trả
  `not_applicable` khi 0 candidate kể cả khi upstream `failed` (file không
  tồn tại / không engine khả dụng) — che lỗi thật, inconsistent với
  `rec_stage.recognize_regions` (Phase 07 vốn propagates `failed`). Thêm
  helper `_no_verification_state`: propagate `failed`, giữ `not_applicable`
  cho EMF/vector và trường hợp success/partial mà không có chữ để verify.
  Smoke: `verify "khong_ton_tai.jpg"` → state `failed`, rc=1, event
  `verify_no_candidates` level ERROR (trước: `not_applicable`, rc=0).
- Smoke verify-replay trên artifact benchmark Phase 07 THẬT (operator
  chạy 18/12, `data/benchmarks/phase07-sanity20/`) — 60/60 file, 0 crash,
  tổng candidates khớp chính xác Phase 07:
  - `primary_only`: 245 candidates (25 inferred / 220 unresolved), 46
    proposals, 0 conflicts (1 engine/region), 121 protected spans.
  - `adaptive`: 269 candidates (26/243), 47 proposals, 0 conflicts, 142
    protected spans.
  - `bounded_compare`: 486 candidates (33/453), 103 proposals, **207
    conflicts** (2 engine/region), 303 protected spans; 9 file
    not_applicable = entry 0 candidates (EMF/detection fail — đúng Phase 07).
  - `verified=0` ở cả 3 mode là ĐÚNG THIẾT KẾ: replay không có pixel nên
    không re-read được; muốn có verified phải chạy `tools/aero_verify.py
    verify <image>` với engine thật (operator chạy).
- Hạn chế: LLM semantic gate chưa chạy (O3 ownership chưa chốt — spec ghi
  "MANDATORY" nhưng phạm vi operator Phase 08 là tối thiểu, ghi DECISION_LOG
  C34); heuristics garbage/unicode chưa validate bằng GT (flags chỉ để
  review); `verified` vẫn cần GT/calibration (A3) để đo độ tin của re-read
  cross-engine; vote port không có dictionary_fix/merge_small bên trong
  (chủ đích — dictionary chạy riêng ở stage); protected preservation là
  so nguyên văn substring (cố ý conservative); text_type handwritten/
  table chưa phân loại được (cần model ảnh — Phase 09+).

## Bằng chứng Phase 09 (implemented 18/12/2026, chờ operator review — C35)

- Phạm vi (operator 18/12): subsystem recovery TỐI THIỂU bounded — tiêu thụ
  unresolved evidence từ Phase 06/07/08, phân loại nghi vấn
  missing/clipped/occluded/unreadable, retry có kiểm soát bằng CHÍNH các
  stage hiện có, phục hồi từ pixels gốc khi có, bảo toàn evidence + ledger
  provenance. KHÔNG dependency mới, KHÔNG LLM, KHÔNG inpainting, KHÔNG sinh
  text, KHÔNG Phase 10, không chạy full regression/benchmark.
- Module mới: `core/aero/recovery.py` (contracts: RECOVERY_VERSION
  "aero-recovery-09", 5 phân loại + unknown định nghĩa viết, 9 kinds signal,
  3 state candidate theo Amendment 3, RecoveryOptions budget cứng
  max_gap_signals=8/max_redetections=4/max_recognitions=8/
  max_reverify_calls=4; hàm thuần `classify_crop`/`crop_metrics`/
  `box_touches_border` — numpy-only), `core/aero/recovery_stage.py`
  (`collect_signals` + `recover` orchestration; recognize/redetect/reverify
  đều inject được; default dựng từ adapters/det_adapters/source_array).
- Integration: `controller.detect_and_recover(...)` (chain preprocess →
  recognize → verify → recover); CLI `tools/aero_recover.py`
  (`recover <image>` full-chain có local redetection PaddlePP-det + variant
  retry buffer Phase 06; `recover-replay <phase08.json> --recognition
  <phase07.json>` offline metadata-only).
- Nguyên tắc trung thực (test-enforced): empty detection KHÔNG thành kết
  luận "không có chữ" (X7 — signal expected_text=None, unknown,
  review_required, event `empty_detection_not_confirmed_missing`); opaque
  occlusion không "nhìn xuyên" (spec §15 — ledger `no_recovery_opaque`);
  `verified` CHỈ qua reverify inject (Phase 08) — mặc định candidates dừng ở
  `inferred` (pixel-grounded, event `reverify_unavailable`); không tổng hợp
  text khi engine trả None/rỗng; llm_calls_used=0 cố định; budget cứng có
  event `recovery_budget_exhausted`/`recovery_gap_cap_reached` + gap còn lại
  review_required trung thực (spec §10); text gốc bất biến — candidates là
  additions có provenance; state propagation failed/not_applicable/partial
  (bài học Phase 08, `_no_verification_state` tương đương).
- Ngưỡng phân loại crop MIRROR quy ước Phase 06 (blank_range=3, blur_limit=
  90) — test `test_thresholds_mirror_phase06_config` assert parity với
  `PreprocessingConfig`, không bịa ngưỡng mới. Thứ tự quy tắc tất định:
  clipping (geometry) → opaque (ptp) → partial (quadrant mixed) → blur
  (laplacian) → unknown.
- Tests: `tests/test_aero_recovery.py` 50 tests OK — 9 nhóm operator
  (clipping phục hồi qua redetection; missed-region retry từ gap hint;
  unreadable retry variant CHƯA thử — loại trừ variant_ref đã thử qua
  candidate Phase 07; occlusion thật → no_recovery; thiếu pixels → no_pixels/
  review trung thực; không fabricate — verified chỉ qua reverify, reverify
  error/unresolved/budget-0; budget cứng; bất biến evidence + ledger;
  deterministic double-run) + parity ngưỡng + state propagation + CLI
  replay. Tổng **180 unit OK** (66 P07 + 64 P08 + 50 P09) + 3 isolation OK
  (`.venv-gpu`; AST scan tự động bắt 2 file mới — không import legacy).
- Fix trong lúc review (18/12): (1) classification refine bằng pixels/
  geometry trước đây chỉ dùng nội bộ, gap report vẫn ghi `unknown` — thêm
  `refined{}` và `_gap_dict(..., refined=...)` để MissingTextReport mang
  classification đã refine (opaque test bắt được bug); (2) tests truyền
  `RecoveryOptions` nhầm vào tham số `verification_result` (positional) —
  sửa thành `options=`.
- Smoke offline recover-replay trên artifact Phase 07 THẬT
  (`data/benchmarks/phase07-sanity20/mode_adaptive`, 20 file qua verify-
  replay): 0 crash; recover states 12 partial / 3 failed (propagate đúng) /
  5 not_applicable (EMF); 250 gaps review_required, **0 recovery
  candidates** — đúng thiết kế (replay không pixel → không attempt được,
  verified bất khả). Muốn recovery thật chạy `tools/aero_recover.py recover
  <image>` với engine thật (operator chạy).
- Hạn chế: contextual reconstruction KHÔNG triển khai (rủi ro fabricate —
  ghi LIMITATIONS + uncertainty); phân loại occlusion/blur là heuristic
  Phase 06 chưa validate GT; LLM/VLM classification (spec §5 experimental)
  không chạy (O3); `between` trong gap report luôn rỗng (chưa có layout
  Pairing — Phase 10); CLI full-chain không wire được reverify (buffers nằm
  trong controller — muốn verified cần gọi Python API với reverify inject);
  redetection chỉ chạy detector đầu tiên có kết quả (deterministic, bounded
  — không ensemble).

## Bằng chứng Phase 10 (implemented 18/12/2026, chờ operator review — C36)

- Phạm vi (operator 18/12): hợp nhất Phase 01–09 sau MỘT entry point controller
  tường minh; global HARD budgets (inference/pixel/recovery) — thời gian vẫn
  ADVISORY; route stage theo evidence + execution state; chống retry loop /
  duplicate inference / ghi đè text trái phép; bảo toàn evidence + alternatives
  + coordinate provenance; wire reverify Phase 08 vào recovery Phase 09;
  occlusion classification = giả thuyết chưa calibration; phân biệt
  empty/unreadable/skipped/failed; layout grouping + reading order hình học
  tối thiểu bảo toàn uncertainty; unified OCR result + execution report;
  CLI + benchmark entry. KHÔNG dependency mới/model/LLM/legacy/production,
  KHÔNG Phase 11, không chạy full regression/benchmark (operator tự chạy).
- Module mới: `core/aero/layout.py` (LAYOUT_VERSION "aero-layout-10";
  `LayoutOptions`/`LayoutItem`/`LayoutResult`; `detect_columns` clustering
  centroid + projection-style gap, `group_lines` overlap-y, `reading_order`
  (columns_ltr TRÁI→PHẢI | global_lines_yx), `semantic_fallback_order` — thuần
  geometry, deterministic, không raise với input hợp lệ; uncertainty luôn mang
  `layout_uncalibrated(P12)`). CLI mới `tools/aero_controller.py` (`run
  <image>` full run_ocr có reverify closure thật; `run-manifest [manifest]`
  benchmark entry point — CHỈ operator chạy, artifact vào out-dir riêng,
  CER/WER=null vì A3).
- `controller.run_ocr(...)`: state machine ARCHITECTURE §4 (INIT →
  RECONSTRUCTED → RECOGNIZED → VERIFIED → RECOVERING → LAYOUTED → FINALIZED;
  ABORTED/DEGRADED/LEGACY_HANDOFF — LEGACY_HANDOFF là seam Phase 11, Phase 10
  không gọi legacy). Cancel/timeout chỉ kiểm tra TẠI stage boundary (spec
  §8): cancel → ABORTED + best-so-far rows đóng gói; vượt thời gian advisory
  → DEGRADED (skip verify/recovery, semantic order). Global budgets
  (`budgets.GlobalBudgets` + `apply_global_budgets`): shrink RECOVERY trước,
  recognition không bao giờ bị đói (spec §9); `stage_attempts_limit=1` mặc
  định ⇒ controller KHÔNG tự retry stage nào. Row schema B.3
  (observed|verified|inferred|review_required), text NGUYÊN VĂN, bbox
  `coordinate_space="image_pixels"` (pixel ảnh nguồn TRƯỚC EXIF — provenance
  Phase 06), proposals Phase 08 chỉ nằm ở `alternatives` (không tự áp —
  D13). Final verification pass (presence + `garbage_flags`): garbage +
  chưa-verified → review_required; verified giữ nguyên + flag
  `garbage_flagged_verified_kept`. Recovery rows: chỉ verified/inferred;
  trùng (region, text) → suppress + event; review_required là gap, không phải
  row. Evidence pack B.4 metadata-only mặc định (Amendment 7 —
  `final_rows_meta` + `text_sha256`); hashes (config/rows/transitions/pack)
  dùng `sha256_json` LOẠI trừ latency/timestamp ⇒ ổn định giữa các run.
  Stage events (recognition/verify/recovery) gộp vào ControllerResult.events —
  evidence đầy đủ. Injection seams (`prepared`, `recognize_fn`, `verify_fn`,
  `recover_fn`) cho test không cần engine.
- Reverify wiring (Phase 08 → 09, Amendment 3): `recovery_stage.recover`
  giờ ghi `buffer_ref` resolve được (variant key hoặc `recover:{signal_id}` —
  crop redetection đăng ký vào bản sao cục bộ `buffers_ext`, KHÔNG sửa dict
  caller) + payload reverify mang `_reverify_buffers`; controller dựng reverify
  closure (từ `verify_fn` inject hoặc `verify_regions` + adapters) tiêu thụ
  payload đó ⇒ recovery candidate CÓ ĐƯỜNG lên `verified` qua cross-engine
  re-read ngay trong CLI full-chain (khác Phase 09 — trước đây buffers nằm
  trong controller không wire được).
- `types.py`: ProcessingState += ABORTED/DEGRADED/LEGACY_HANDOFF (additive);
  AeroConfig += `level_cap="deep"` (B.1) — escalation theo bằng chứng CHƯA
  triển khai (P12 chưa calibration), chỉ ghi event `level_cap_recorded`.
- Tests: `tests/test_aero_layout.py` (17) + `tests/test_aero_controller_full.py`
  (48) = **65 tests mới OK** — stage routing/transitions, propagation
  failed/not_applicable, stage_attempts_limit (1: không retry; 2: retry có
  event), global budgets (shrink recovery trước, tạo RecognitionBudget/
  RecoveryOptions mặc định khi None, pixel gate tắt redetection), reverify
  payload contract + availability, verified protection (D13) + alternatives +
  duplicate suppression + empty text, coordinate consistency (crop/parts
  fallback, không-geometry cuối), multi-column order qua controller +
  ambiguous layout, cancel/timeout boundaries, determinism (rows + hashes;
  hash-excludes-latency tất định), immutability inputs + pack metadata-only,
  unreadable ≠ row. Tổng **267/267 unit OK** (180 cũ + 65 mới + 22
  test_aero_controller) + **3/3 isolation OK** (`.venv-gpu`; controller.py
  vẫn không import legacy).
- Smoke CLI ảnh thật (1 ảnh, `--no-redetect`, `.venv-gpu`, 18/12):
  state=partial (verification/recovery partial — trung thực); 16 rows
  (1 verified thật qua cross-engine re-read, 3 inferred, 12 review_required
  với flag `reread_rejected`); transitions đủ 6 bước; layout
  global_lines_yx + `layout_uncalibrated(P12)`; pixel_consumption ghi
  222478; events stage (recognition/verify/recovery) gộp đủ. NOT a benchmark
  — operator chạy `run-manifest` khi muốn evidence corpus.
- Hạn chế: (1) layout tham số uncalibrated (P12/O4) — cột chỉ ép khi gap rõ
  (≥1.2×threshold), không bảng/ô hàng (experimental), caption/drawing chỉ là
  cờ bất định; (2) hai region khác key nhưng cùng bbox+text (artifact
  tile-overlap từ Phase 03/04) vẫn thành 2 rows — dedupe cấp region là việc
  của arbitration, controller không tự gộp; (3) recovery events mang
  `stage='verify'` (recovery_stage tái dụng `make_event` Phase 08 — giữ
  nguyên văn, không sửa); (4) level escalation, contextual reconstruction,
  LLM gate vẫn hoãn (P12/O3); (5) `run-manifest` chưa chạy (operator).

## Tích hợp language routing (18/12/2026 — C37, sau A/B engine)

- Policy operator sau A/B trên 2 ảnh GT: region tiếng Việt để VietOCR đọc
  (engine phục hồi dấu), còn lại để Tesseract. Tích hợp dạng POST-CONSENSUS,
  mặc định TẮT, bật bằng `--language-routing` (CLI `tools/aero_controller.py`;
  env `SILVER_VIETOCR_WEIGHTS` cho weights VietOCR).
- Module mới `core/aero/langdetect.py` (port trung thực `_language` legacy,
  thuần text, isolation-safe): combining mark/đ ⇒ vie; phrase không dấu ⇒ vie;
  ≥2 từ `_ENGLISH` ⇒ eng; còn lại None. Probe chạy trên text CÓ dấu của
  `routing_probe_engine` (mặc định `vietocr_rec`) vì paddle rec bỏ dấu nên
  không detect ngôn ngữ trên output của nó được.
- `rec_stage`: closure `route_engine`/`route_run` (cache + hard budget +
  ngữ nghĩa empty giống ladder; inference routing tính chung
  `max_inference_calls`); candidate routed thành consensus, first-pass giữ
  trong candidates; guard `digit_mismatch_routed_firstpass` +
  `word_mismatch_routed_firstpass` (fold bỏ dấu + bỏ khoảng trắng — spacing
  không bị tính là khác từ); thiếu adapter / hết budget ⇒ giữ consensus +
  event tường minh. `controller.build_rows`: text first-pass vào
  `alternatives` của row (gate `language_routing`) — bảo toàn evidence, D13.
- Tests: `tests/test_aero_language_routing.py` (17) — tổng suite **284/284 OK**
  + isolation 3/3.
- Chạy thật (artifact gốc `data/verify/p10_cad_routing.json`,
  `data/verify/p10_baogia_routing.json`): báo giá 59/59 fragment GT, **0 lỗi chữ số**,
  dòng vi có dấu đầy đủ ('Cửa lưới chống muỗi Minh Trâm'), dòng non-vi sạch
  qua Tesseract ('website : cuachongmuoi.info' verified); 106/120 row
  review_required vì re-read cross-engine lệch dấu (trung thực nhưng ồn).
  CAD: dấu nhãn sửa đúng ('RAY NHÔM TRÊN', 'LƯỚI NHỰA XÉP') nhưng VietOCR
  mang tới regression ('THANH KẾO', 'TRAY NHÔM DƯỚI', '1870'→'1876') — các
  case lệch skeleton được guard cờ + first-pass nằm trong alternatives; case
  chỉ lệch dấu (THANH KẾO) guard không bắt nổi (hạn chế — cần gate từ điển/
  LLM O3). Chữ xoay dọc ('2400', nhãn phải) vẫn miss ở mọi engine — lỗi
  detection/rotation, không phụ thuộc engine.

## Rectify-first ladder (18/12/2026 — C38)

Bối cảnh: operator test ảnh hiện trường `DSC_8714.jpg` (chữ nghiêng ~8–10°,
tương phản thấp) ra garbage. Chẩn đoán cho thấy rectify ĐÃ tồn tại từ Phase 06
(`route()` sinh variant `deskew`/`rectify` khi |orientation_deg| ≥ 2°, decisions
dump xác nhận `kept inclined_major_axis` trên mọi region nhãn) — nhưng
`ladder_for()` đặt `original` trước và escalation adaptive dừng ở rung đầu
chấp nhận được, nên read yếu của original nghiêng chặn rung deskew không bao giờ chạy.

Thay đổi (một quy tắc góc đo được, không branch theo case):
- `RecognitionOptions.deskew_first_angle_deg` (mặc định 2.0, `None` = tắt) +
  validate [0, 90].
- `rec_stage.ladder_for()`: khi variant đầu (original) nghiêng ≥ ngưỡng và có
  variant deskew/rectify mang buffer ⇒ đặt variant rectified lên đầu ladder.
- CLI `--no-deskew-first` (baseline A/B) ở `run` + `run-manifest`.
- `tests/test_aero_rec_stage.py::DeskewFirstTests` (5 test) — full suite
  **289/289 OK**.

Chạy engine thật (artifacts ở `data/verify/`):
- CAD `p10_cad_df.json`: nhãn dọc phải `'20'` (misread) → **`'THANH NHÔM BNG'`**
  — rung rectified thắng rõ rệt.
- Báo giá `p10_baogia_df.json`: comparator KHÔNG đổi so với baseline trước
  C38 (EXACT 13 / MARKS_LOST 6 / CHAR_ERR 2 / FUZZY_HI 28, 0 lỗi chữ số) —
  không regression.
- Ảnh `p10_photo_df_*.json`: MIXED — routing đọc `HÒ SƠ THIẾT` đủ dấu (trước
  `HO SƠ THIÊT`), nhưng khối nhãn vẫn garbage vì **det gộp 3 dòng nghiêng thành
  1 polygon** (rec assumption 1 dòng/crop); thí nghiệm xoay toàn cục +8° chứng
  minh det tách dòng đúng khi ảnh được làm thẳng trước.

Kế tiếp (chờ operator duyệt): page-level deskew — ước lượng góc nghiêng chủ
đạo từ góc các polygon det lượt đầu, xoay source rồi chạy detect+preprocess
lại, map bbox ngược về không gian ảnh nguồn; cần seam nhận mảng trong
detect/preprocess (hiện preprocess decode từ `path`). Rotational
det-ensembling (det trên bản xoay 90°) vẫn là remedy đồng nhất cho det MISS
(vd: dimension `2400` trái CAD), khác vấn đề merge này.

## Phase 11 — Integration & Production Readiness (implemented 18/12/2026, chờ operator review — C39)

AERO (V2) được tích hợp vào app qua **đúng một điểm chạm** tại
`core/ocr/ocr_router.open_ocr` (MASTER_SPEC §7): opt-in bằng env
`SILVER_AERO_ENABLED=1`, mặc định TẮT (legacy vẫn là đường chuẩn), bundled
runtime (`SILVER_BUNDLED_RUNTIME=1`) **không bao giờ** dùng V2 (B9).

Thay đổi:
- `core/aero/compat.py` (mới) — seam module duy nhất nhìn thấy object legacy,
  qua **injection** (không import `core.ocr`/`core.processing` — isolation):
  - `resolve_flags`: precedence bundled > kill-switch > stage flags > defaults
    (`SILVER_AERO_ENABLED`, `SILVER_AERO_LANGUAGE_ROUTING`, `SILVER_AERO_NO_DESKEW`).
  - `RowMapper.map`: controller rows → row schema legacy (B2) + parity filter
    như legacy (confidence < minimum hoặc không alnum ⇒ drop; rows rỗng ⇒
    `image_reader` phát hành chuỗi B5 như cũ) + `content_no_marks` khi no_marks
    (B6, hàm bỏ dấu inject từ wiring) + `provenance.aero {state, content_hash,
    evidence_ref}`.
  - `LegacyCompatAdapter`: V2 lỗi ⇒ fallback legacy **per-image** + event
    in-process (không raise); `.emf` và PDF seam (`pdf_page`/`pdf_image_retry`)
    delegate legacy; `no_marks`/attribute lạ delegate legacy; `stats()`.
  - `audit_aero_rows`: mutation guard — row V2 bị downstream sửa không ghi
    `provenance.downstream_edit` ⇒ content_hash mismatch, BÁO CÁO không chặn.
  - `build_compat_ocr`: tắt ⇒ trả legacy **nguyên bản** (rollback = kill-switch
    env, không cần thay code).
- `core/ocr/ocr_router.py`: wiring env-gated cuối `open_ocr` (lazy import).
- `core/processing/pipeline.py`: cờ `--aero` + round-trip settings + set env
  `SILVER_AERO_ENABLED=1` cho subprocess (pattern LLM; bundled không set).
- `app/workers/processing_worker.py`: tham số `aero` → `--aero`.
- `app/pages/input_page.py` + `app/main_window.py`: checkbox "OCR engine AERO
  (thử nghiệm)"; **ẩn khi bundled runtime**.
- `tests/test_aero_controller.py::IsolationTests`: cho phép ĐÚNG MỘT ngoại lệ
  allowlist cho điểm chạm wiring, thêm test bắt wiring phải lazy (trong
  function) + gated env + chặn bundled; mọi file legacy khác vẫn cấm tuyệt đối.
- `tests/test_aero_integration.py` (mới, 36 test): flag matrix + precedence,
  rollback identity, RowMapper parity/schema/no_marks, mutation detection,
  fallback per-image, delegation PDF/EMF, privacy (event không mang nội dung,
  không ghi đĩa, `AeroConfig.persist_content=False` mặc định), wiring open_ocr
  (mặc định legacy / opt-in adapter / bundled không V2).
- `tools/aero_bench.py` (mới): A/B legacy vs AERO qua seam — cold/warm latency,
  RSS (psutil/WorkingSet), coverage, failure/fallback; accuracy CHỈ tính khi có
  GT verify (`evaluate --gt`), không GT ⇒ null + lý do.

Verify: suite AERO **326/326 OK** (289 trước đó + 36 integration + 1 isolation
mới; không chạy full regression/benchmark theo spec — operator tự verify).
Smoke `tools/aero_bench.py run` 1 ảnh (KHÔNG phải benchmark): legacy 4 dòng /
AERO 8 dòng, 0 fallback; RSS delta legacy ~50MB vs AERO ~851MB (AERO nạp thêm
pipeline models — limitation ghi vào PRODUCTION_READINESS).

Limitations / chờ duyệt (chi tiết trong `docs/ocr/PRODUCTION_READINESS.md`):
- PDF seam của adapter delegate legacy (V2-for-PDF cần array seam ở
  detect/preprocess); page-level deskew (residual ảnh C38) cũng chờ seam này.
- Mutation guard mới ở mức PHÁT HIỆN (audit); hook chặn/ghi tại `fill_silver`
  (X2/A6/P10) là touchpoint ngoài — cần operator duyệt trước khi gắn.
- Mặc định production vẫn legacy; bật V2 cần A/B sign-off (A2/A3 + GT).

## AERO V3 — Final Decision Engine (implemented 21/12/2026, chờ operator review — C44)

Master prompt V3 (người dùng 21/12/2026), ưu tiên Decision Engine → Character
Alignment → Cross-region → Calibration. Đã implement:

- `core/aero/decision/` (mới): alignment (DP + lớp dễ nhầm §8.1 chỉ làm bằng
  chứng), scoring (7 term; calibrated luôn `None` — A3), 3 arbiter
  (numeric/text/technical theo protected_spans), crossregion (support-note,
  không chép text), engine (`decide_regions`; state verified|accepted|
  conflict|unresolved).
- Controller: state DECIDED sau RECOVERING; `run_decision` default True;
  lỗi ⇒ giữ consensus Phase 07/08; conflict/unresolved ⇒ row
  `review_required` + `provenance.aero.decision` + flags.
- Output: `aero_final.jsonl` chỉ chứa reading được chọn không xung đột
  (loại `review_required`/`conflict`/`unresolved`); mới có
  `aero_unresolved.jsonl` (candidates + reason, không mất dữ liệu); wire vào
  `pipeline.py`.
- Evidence: 905/905 tests OK; E2E 3 ảnh thật qua `LegacyCompatAdapter`
  (chi tiết C44 trong DECISION_LOG).

Chưa làm (có chủ đích): confidence calibration (chặn A3/GT), cross-region
image-evidence (SSIM), A/B `min_distinct_engines` trên corpus GT (cần
operator duyệt — rules 4.1). Benchmark ảnh người dùng chỉ định: 2/3 ảnh
không có trong corpus local.

### AERO V3.1 — 7 yêu cầu operator R1-R7 (implemented 21/12/2026 — C45)

Master prompt V3.1 (người dùng 21/12/2026). Đã implement:

- **R1** `core/aero/decision/grouping.py` (mới): gom region chồng lấn bbox
  (overlap ≥ 0.6) + cùng text (fold-equal hoặc skeleton ≤ 2) thành MỘT vùng
  chữ thực tế trước phân xử — một decision, một row; chữ giống nhau ở vị trí
  KHÁC không gộp; chồng lấn nhưng text không liên quan ⇒ không gộp + note
  review. Row thành viên cluster không phát hành (`region_cluster_merged`
  event + `provenance.cluster_members` của row primary).
- **R2** Trạng thái row THEO decision: verified→`verified`,
  accepted→`observed`, conflict/unresolved→`review_required`; trạng thái
  verification cũ không ghi đè quyết định (flag `decision_verified`/
  `decision_accepted`/`decision_conflict`/`decision_unresolved` trên mọi row
  có decision).
- **R3** `disputed` (text đối thủ + vị trí ký tự tranh chấp qua char_diff/
  word_diff) trong RegionDecision/unresolved record; `reread_attempted` +
  event `conflict_without_reread` khi conflict/unresolved chưa có bằng chứng
  re-read (EVIDENCE_REREAD).
- **R4** Một ứng viên KHÔNG tự động là bằng chứng: accepted chỉ khi
  ≥ `min_distinct_engines` engine độc lập cùng một phía hoặc verified re-read;
  còn lại `insufficient_evidence_single_candidate` /
  `single_reading_phase08_unresolved` ⇒ unresolved. Term scoring
  `preprocessing_stability` luôn loại (variant preprocessing ≠ bằng chứng độc
  lập).
- **R5** Recovery đi qua Decision Engine (`decide_regions(recovery=...)`;
  engine `recovery` không tính là engine độc lập; region recovery không có
  trong recognized ⇒ decision tổng hợp `recovery:<id>`); row recovery chỉ
  phát hành final khi decision CHỌN, ngược lại `review_required` +
  `provenance.decision`. `rec_stage`: routed dưới `output_minimum` được GIỮ
  làm candidate (cờ `below_output_minimum_kept`, không thành consensus) thay
  vì vứt trước phân xử; digit-mismatch vẫn loại (C41).
- **R6** `export_aero_unresolved`: candidates là object
  `{text, confidence, engine}` + `aero_state` + `disputed` +
  `reread_attempted`; reading suspect không đạt cổng phát hành final cũng
  được bảo toàn (reason `suspect_reading_not_final`).
- **R7** Trước/sau trên 4 ảnh thật (harness
  `.opencode/tmp/aero_v3r7_harness.py`, artifacts `data/verify/aero_v3r7/`):

  | ảnh | rows | final | unresolved | dup pairs | giây |
  |---|---|---|---|---|---|
  | cad 1.jpg | 7→7 | 0→0 | 7→7 | 0→0 | 20→20 |
  | cad 2.jpg | 6→6 | 2→2 | 4→4 | 0→0 | 11→11 |
  | cad 3.jpg | 26→26 | 3→3 | 23→23 | 0→0 | 32→31 |
  | HDR | 373→**349** | 37→**46** | 336→**303** | 84→**59** | 209→196 |

  HDR: 24 row duplicate bị cluster gộp, verified 36→45; **0 cặp duplicate
  trong các row final** (cả before lẫn after); text lặp trong final
  (`5400`×4, `220`×4, ...) đều ở vị trí khác nhau (overlap 0.0 — hợp lệ).
  CAD không đổi nội dung (xung đột từ trước vẫn còn) — reason report cải
  thiện (mọi row có decision đều mang reason). Suite **923/923 OK**.
  Lưu ý trung thực: GT chỉ có cho `1.jpg` (8 nhãn) — `2.jpg`/`3.jpg`/HDR
  chưa có GT local nên chỉ so sánh cấu trúc (rows/final/dups/time), không
  đo correct/wrong được. Retest chi tiết 21/12 (script
  `.opencode/tmp/aero_v3r7_report.py`, artifacts `report_v31_*.json` +
  `report_v31.txt`): GT `1.jpg` exact **4/8** ở bất kỳ trạng thái nào
  (`1870`, `RAY NHÔM TRÊN`, `LƯỚI NHỰA XÉP`×2), 3 nhãn còn lại chỉ ở dạng
  near-miss trong unresolved (`THANH KẾO`↔`THANH KÉO`, `THANH NHỒM
  ĐỨNG`↔`THANH NHÔM ĐỨNG`, `TRAY NHÔM DƯỚI`↔`RAY NHÔM DƯỚI`), `2400`
  miss từ detection (đã chẩn đoán 18/12 — text dọc, thiếu rotation
  variant); 0/8 vào final vì mọi vùng đều conflict hoặc single-reading
  chưa được re-read verified — đúng thiết kế "không đoán".

Chưa làm (V3.1): re-read mức crop từng ký tự tranh chấp (mới có
cross-engine re-read cấp region — limitation đã ghi trong engine); word-level
disputed crop cần seam buffer riêng.

### AERO V4 — Search-Oriented OCR (implemented 21/12/2026 — C46)

Master prompt V4 (người dùng 21/12/2026): tổ chức lại quanh mục đích TÌM
KIẾM. Đã implement:

- **4 trạng thái decision** `verified | searchable | unresolved | deferred`
  (`core/aero/decision/engine.py`): verified = re-read verified / ≥2 engine
  độc lập đồng thuận từng chữ / đồng thuận vị trí word (literal quan sát
  sạch nhất, không ghép chuỗi mới); searchable = một fold class qua cổng
  chất lượng `_quality_ok` (conf hiệu chuẩn theo engine, không phải thẩm
  quyền duy nhất); deferred = vùng không có chữ cái (số thuần) — giữ tọa độ
  trong `silver_base.jsonl`; mã có chữ cái (`HD100`, `Đ12`) exact-match,
  không fuzzy.
- **Recognition**: VietOCR primary, Tesseract fallback (Paddle Recognition
  đã gỡ khỏi app — C47; detection nay là VLM grounding qwen3.5 qua Ollama
  local, xem C47).
- **Output + index**: `aero_search.jsonl` mới (verified+searchable, có
  `state`); `pipeline/silver_transfer/search_silver.py` + `--aero-search`
  nạp vào chỉ mục (cột `state`, penalty verified>searchable, fuzzy chỉ cho
  từ chữ ≥5 ký tự không số). `searchable` không vào final/filled/handoff.
- **Benchmark before/after** (`.opencode/tmp/aero_v4_bench.py`, artifacts
  `data/verify/aero_v4/bench_v4.json`; chi tiết + bảng số trong C46):
  3.jpg recall **4/7 vs 0/7** (legacy), LCM 1.pdf **23 vs 0** entry search,
  HDR **91.8s vs 130.4s** (−30%); suite **947/947 OK**. Trung thực: 3
  keyword miss trên 3.jpg là lỗi nhận dạng (chữ CAD xoay garbled + 1 miss
  detection), không phải tầng decision; HDR final giảm 19→12 (luật verified
  chặt hơn) nhưng bù bằng 38 searchable; GT chỉ có cho `1.jpg`.

Chưa làm (V4): sửa nhận dạng chữ CAD xoay (nguồn miss chính trên 3.jpg) —
cần rotation variant ở tầng detection/recognition, ngoài phạm vi refactor
này; hybrid PDF sample cho benchmark chưa tìm được trong corpus local.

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
5. **Câu hỏi mở ảnh hưởng thiết kế**: ~~O1 (public rec API)~~ đã trả lời bằng
   probe Phase 07 (C33); O10 (public det access), O3 (LLM repair ownership),
   O4 (layout investment), O7 (VRAM budget đo thật).

## Việc kế tiếp

1. Operator review Phase 10 (Global Controller & Layout) + chạy
   `tools/aero_controller.py run <image>` và `run-manifest` với engine thật
   trên sanity-20 khi muốn evidence corpus (agent không chạy benchmark).
2. Operator review Phase 09 (recovery tối thiểu) + chạy
   `tools/aero_recover.py recover <image>` với engine thật trên vài ảnh
   sanity-20 để có evidence redetection/variant retry thật (replay không có
   pixel — 0 candidates là đúng thiết kế).
3. Operator review Phase 08 + chạy `tools/aero_verify.py verify <image>`
   với engine thật trên vài ảnh sanity-20 để có evidence `verified`
   (replay không có pixel — verified=0 là đúng thiết kế); Phase 06/07
   benchmark sanity-20 đã chạy xong 18/12 (operator báo "ổn").
4. Song song: xin phê duyệt A2 để chạy baseline legs; A3 để bắt đầu GT
   annotation (quy trình ANNOTATION_FORMAT §5, drafts đã sẵn) — GT sẽ mở khóa
   precision/recall/F1 thật cho detection Phase 03 và calibration cho Phase
   07 + layout Phase 10.
 5. ~~Probe kỹ thuật O1/O10~~ — **O10 đã trả lời bằng probe (C28)**: không có
    raw map; ~~O1 (public rec API)~~ **đã trả lời bằng probe Phase 07 (C33)**:
    `paddleocr.TextRecognition` public, xem Bằng chứng Phase 07.
 6. SigLIP (O12/C22): chỉ khi có approval deps (A4) — không tự cài.
 7. Calibration tile geometry (P16 mở rộng): cần GT + corpus lớn hơn để so
    2400/240 với phương án khác bằng số đo OCR thật — Phase 02 chỉ lập kế
    hoạch, chưa validate độ tối ưu.
 8. Operator review AERO V3 (C44): chạy decision engine với engine thật trên
    sanity-20 (`tools/aero_controller.py` hoặc qua seam app khi
    `SILVER_AERO_ENABLED=1`) để đối chiếu `aero_final.jsonl` vs
    `aero_unresolved.jsonl`; nếu tỷ lệ unresolved quá cao trên corpus, A/B
    `min_distinct_engines` (1 vs 2) + weights trên GT (cần A2/A3).

## Quy ước cập nhật

- Mọi thay đổi trạng thái trong file này đi cùng thay đổi code/tài liệu tương
  ứng (rules 7.3).
- Không đánh dấu phase hoàn thành khi acceptance criteria chưa chạy thật
  (rules 7.2).
- Artifact kiểm tra/test (JSON kết quả chạy engine thật) được gom vào
  `data/verify/`; mẫu test/sample cũ vào `data/test-samples/` (cả hai nằm
  trong `data/` đã gitignore) — không để rác ở workspace root. Tham chiếu
  trong docs phải trỏ theo đường dẫn này.

## AERO V3 — chế độ gọn

Khi AERO và language routing bật, app mặc định dùng chế độ gọn.
Đặt `$env:SILVER_AERO_LEAN="0"` trước khi khởi động để chạy lại luồng cũ.
Đặt `$env:SILVER_AERO_LEAN="1"` để bật lại.

- PaddleOCR đọc trước. Với nhãn chữ, VietOCR đọc đối chiếu. Chỉ gọi
  Tesseract khi chưa khớp hoặc khi vùng là số, mã hay ký hiệu.
- Tối đa ba lượt ở bước recognition cho từng vùng phát hiện trong cấu hình
  app. Bước verify còn kiểm tra riêng xung đột chữ số. Recovery giới hạn
  một lần nhận dạng bổ sung cho cả ảnh.
- Chỉ chọn chuỗi thực sự có trong các ứng viên. Với nhãn nhiều từ, một
  ký tự biên ở đầu có thể bỏ qua khi so khớp nếu có engine khác đã đọc
  chính xác nhãn sạch. Không áp dụng quy tắc này cho số và mã.
- So sánh cùng ảnh bằng engine_calls trong sự kiện recognition_complete
  và rereads trong verification_complete. Số vùng phát hiện trước gom có
  thể lớn hơn số dòng trong final và unresolved cộng lại.

## Ưu tiên tìm kiếm nhãn và mã (AERO V4 — C46)

Khi bật AERO trong app, mặc định `SILVER_AERO_SEARCH_TEXT_ONLY=1` — chế độ
search-oriented (C46). Vùng không có chữ cái (số thuần) được bỏ qua ở bước
gọi engine phụ và xác minh; chế độ này tắt Recovery cho cả ảnh. Quyết định
`deferred` giữ tọa độ và kết quả thô trong `silver_base.jsonl`, không xuất
sang final, unresolved, filled hay chỉ mục nội dung. Mã có chữ cái như HD100
và Đ12 được đối chiếu đầy đủ và không bao giờ fuzzy. Phần PDF tách chữ trực
tiếp không đổi.

Vùng một fold class đạt cổng chất lượng được phát hành `searchable` vào
`aero_search.jsonl` (cùng `verified`); các row này không vào final/filled/
handoff. Với nhãn nhiều từ, chỉ chọn một chuỗi đã có trong OCR khi từng từ ở
đúng vị trí được ít nhất hai engine độc lập xác nhận (đồng thuận vị trí
word). Không ghép chuỗi mới.

Chỉ mục: `--aero-search` nạp `aero_search.jsonl` (bảng chunks + cột
`state`); search keyword xếp verified trên searchable; fuzzy (difflib
≥ 0.85) chỉ cho từ chữ ≥5 ký tự không số — mã exact-match.

Rollback: đặt `$env:SILVER_AERO_SEARCH_TEXT_ONLY="0"` trước khi mở app và
chạy batch mới từ ảnh gốc (hành vi V3.1). Paddle Recognition đã gỡ khỏi app
(C47) — không còn env rollback; detection AERO mặc định là VLM grounding
(`vlm_ground_det`, cần Ollama local + model vision). Chỉ mục đã tạo không
tự cập nhật.
