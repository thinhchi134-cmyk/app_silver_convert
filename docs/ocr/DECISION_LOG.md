# AERO OCR V2 — Decision Log

Trạng thái: ĐỀ XUẤT — chờ phê duyệt con người. Cập nhật cùng thay đổi với code
(rules 7.3). Mỗi mục ghi ngày, nguồn bằng chứng, và điều kiện rollback.

## 1. Đã xác nhận (confirmed — đã có căn cứ, không cần phê duyệt lại)

| # | Quyết định | Căn cứ | Ngày |
|---|---|---|---|
| C1 | Số hiệu phase 00–11 đóng băng theo MASTER_SPEC | Chỉ thị đề bài Phase 00C | 18/12/2026 |
| C2 | Selective rewrite: giữ hệ chuyển đổi + legacy OCR; V2 cô lập trong package mới (đề xuất `core/aero/`) | Chỉ thị đề bài; AUDIT §9.2 "build the seam, not a fork" | 18/12/2026 |
| C3 | 4 seam công khai là hợp đồng bất biến: `open_ocr`, `ocr.image`, `ocr.pdf_page`, `ocr.pdf_image_retry` | [verified] AUDIT §7; chỉ thị "preserve existing public OCR seams" | 18/12/2026 |
| C4 | Legacy fallback luôn trực; `AERO_ENABLED` mặc định false | Chỉ thị "keep legacy available as fallback" | 18/12/2026 |
| C5 | Bundled runtime (`SILVER_BUNDLED_RUNTIME=1`) luôn Tesseract-only legacy, không V2 | [verified] `main.py:11-16`, `pipeline.py:489-497`, `tesseract_engine.py:12-22`; chỉ thị "preserve bundled-runtime behavior" | 18/12/2026 |
| C6 | Controller là quyền quyết định cuối cùng; pass độc lập không ghi đè text đã verified | Chỉ thị Phase 10; bài học D13 AUDIT | 18/12/2026 |
| C7 | Cấm so sánh trực tiếp confidence chưa hiệu chuẩn giữa engine khác nhau | Chỉ thị Phase 07; [verified] D16 AUDIT (votes không calibration) | 18/12/2026 |
| C8 | SigLIP chỉ là semantic routing signal; không reject ảnh vì xác suất chữ thấp; không localize | Chỉ thị Phase 01 | 18/12/2026 |
| C9 | Empty output ≠ "không có chữ" ≠ "nhận dạng thất bại"; chỉ kết luận qua người xác minh GT hoặc nhãn inferred của Phase 09 | Chỉ thị benchmark context; OUTPUT_PROVENANCE.md; ANNOTATION_FORMAT.md | 18/12/2026 |
| C10 | Không fabricate threshold/weight/kết quả model; threshold mới phải có nguồn (legacy đã đo / benchmark trong repo / quyết định người) | Chỉ thị; DEVELOPMENT_RULES 7.2; lịch sử regression (memories) | 18/12/2026 |
| C11 | A/B một biến một lần; benchmark artifacts trong `data/benchmarks/` (gitignore, không commit dữ liệu khách hàng) | Memory `ab-test-one-variable`; constraint dự án | 18/12/2026 |
| C12 | Reuse legacy chỉ qua adapter theo phân loại KEEP/WRAP/REFACTOR của AUDIT §5; gate chống hallucination (ocr_diacritic, correction_rules, hybrid `_supports_change`, ensemble vote core) là tài sản bắt buộc port | AUDIT §5, §9.3 | 18/12/2026 |
| C13 | Percentile nearest-rank của harness giữ nguyên (warm p95 > overall p95 là artifact mẫu nhỏ, không "sửa") | LEGACY_BASELINE.md §3; quyết định 00B.3 | 18/12/2026 |
| C14 | Suite unittest 215 tests là regression gate cứng; pytest không được đưa vào mà không approval | [verified] AUDIT §8 (pytest not installed); suite hiện hành | 18/12/2026 |
| C15 | **Amendment 1**: Phase 00 là preparation-only (audit, benchmark, architecture); không tạo Phase 00D/00E riêng |Authorization Phase 01 | 18/12/2026 |
| C16 | **Amendment 2**: Phase 01 merge Foundation tối thiểu (contracts, events, evidence refs, controller tối thiểu, budgets) + Image Intelligence; roadmap 01–11 giữ nguyên | Authorization Phase 01 | 18/12/2026 |
| C17 | **Amendment 3**: visual recovery từ pixels ảnh gốc có thể thành `verified` sau evidence validation; context-only reconstruction luôn `inferred` | Authorization Phase 01 | 18/12/2026 |
| C18 | **Amendment 4**: fragment reconstruction phải validate group-level consistency, không chỉ connected components / graph connectivity bắc cầu | Authorization Phase 01 | 18/12/2026 |
| C19 | **Amendment 5**: adaptive preprocessing phải dùng region-level quality profiles bên cạnh global profile | Authorization Phase 01 | 18/12/2026 |
| C20 | **Amendment 6**: detection arbitration xử lý duplicates cross-tile/cross-scale kể cả khi chỉ một detector | Authorization Phase 01 | 18/12/2026 |
| C21 | **Amendment 7**: persist ảnh khách hàng/crops/text trích xuất TẮT mặc định tới khi có privacy & retention policy (A11/O9) | Authorization Phase 01 | 18/12/2026 |
| C22 | **SigLIP semantic routing TRÌ HOÃN khỏi Phase 01**: `transformers` không có trong `.venv-gpu`, không checkpoint; không cài dependency mới, không viết adapter placeholder, không thay bằng Ollama vision (Task 7). Controller chỉ ghi event `siglip_deferred` khi `siglip_enabled=True` (mặc định False). O12 giữ mở cho phase sau | Implement Phase 01 (`core/aero/controller.py`) | 18/12/2026 |
| C23 | **Hình dạng ImageProfile Phase 01**: ghi metricsRaw kèm method-version + unit + limitations (blur/noise/contrast/brightness/exposure/gradient + local grid); KHÔNG có `quality_confidence` và KHÔNG gán bucket text-presence (`likely/possible/unlikely`) vì chưa calibration — chỉ trả `status: heuristic/unavailable` + metric thô; measurement không khả dụng → `None`, không bịa số | Implement Phase 01 (`core/aero/types.py`, `metrics.py`, `stages.py`) theo ràng buộc Task 4/6 + spec Phase 01 §5/§14 | 18/12/2026 |
| C24 | **Phase 01 ĐÃ DUYỆT** bởi người dùng (18/12/2026) cho phép tiếp tục phát triển; Phase 02 (Adaptive Resolution & Tiling) được authorization với phạm vi nghiêm ngặt: không detection/recognition/LLM/SigLIP, không cài dependency, không sửa hành vi Phase 01/legacy, artifact mới vào thư mục gitignore mới | Thông báo duyệt của người dùng trong phiên làm việc | 18/12/2026 |
| C25 | **Quy ước tọa độ Phase 02**: `TransformChain` (affine float64, pixel-edge liên tục, bbox half-open) tách biệt với `CoordinateMapper` integer Phase 01 (source↔normalized exact); EXIF 1–8 là ma trận nguyên, đã test nhất quán với mapper tại tâm pixel cả 8 chiều; **làm tròn duy nhất một lần** tại `export_box_raster`; `TileSpec.raster_box` = cửa sổ crop nguyên TUYỆT ĐỐI trong không gian resized do planner tính một lần (provider không làm tròn lần hai); round-trip liên tục và round-trip rasterized đo kiểm tách biệt. Quality chỉ ghi `quality_context` (routing geometry-deterministic vì chưa calibration); geometry 2400/240 là neo tham chiếu tài liệu hóa (`validated_optimal=False`); multiscale = thực nghiệm, mặc định tắt; scale native dùng identity resize (crop bit-exact, tiết kiệm ~186MB bản resize 62MP thứ hai) | Implement Phase 02 (`core/aero/transforms.py`, `resolution.py`, `tile_provider.py`) theo MASTER_SPEC §10/§14 + ràng buộc coordinate rules | 18/12/2026 |
| C26 | **Phase 02 provisional approval + review fixes**: người dùng DUYỆT TẠM THỜI Phase 02 và chấp nhận 3 deviations (D1 `TileSpec.raster_box` trong contract; D2 không gian TransformChain khai báo tường minh/invertible, kết thúc tại `CoordinateMapper` — không có hệ tọa độ thứ hai không kiểm soát; D3 overlap 240 giữ neo legacy, chưa calibrate line-height). 8 yêu cầu review đã hoàn thành với kết quả đo thật: (1) ngân sách phân loại **HARD vs ADVISORY** (`BUDGET_ENFORCEMENT` trong `resolution.py`, serialize vào `plan.budgets.enforcement`; mọi action degradation mang tag `enforcement`) — hard budget không bao giờ vượt âm thầm: hành động tuân thủ xác định hoặc FAILED `plan_infeasible` tường minh (vd: `max_tiles_per_scale` + `max_pixels_per_tile` không đồng thời thỏa); advisory (`max_total_planned_pixels`, time budgets) khi vượt chỉ ghi tường minh, không cắt plan; (2) hết mâu thuẫn bảo toàn native vs context-only fallback: **bỏ** automatic context-only downgrade — `max_tiles_per_scale` tuân thủ bằng tăng `tile_size` tất định (bước 1px, `_grow_tile_to_fit`), giữ coverage + native detail; (3) `TileSpec.content_key` = danh tính nội dung pixel (không chứa scale_id/tile_id): ảnh nhỏ ctx == native vẫn GIỮ đủ metadata cả hai tile trong plan, nhưng `TileProvider` dedup bằng memo bounded (`dedup_max_entries=4`, giữ tham chiếu mảng read-only, flag `dedup_hit`) — Phase 03 reuse inference input an toàn; verify thật logo-cotec 186×126: content_key trùng, mảng share; (4) `execution_order(grouped=True)` + `tile-bench --order grouped` (mặc định): brotex 62MP experimental evictions **11 → 2** (= số scale − 1), controller vẫn tự do lập lịch; (5) kiểm tra ngân sách/contract chạy **trước mọi cấp phát pixel** (planning thuần số học; provider validate resample/target/bounds trước resize/crop; dedup hit skip cấp phát) — regression test bằng mock; (6) +16 regression tests → **381/381 OK**; (7) suite đầy đủ chạy lại xanh; (8) review phát hiện + fix **bug thật**: composition float64 đẩy `ceil()` vượt 1px biên target (brotex 10503→5252 @0.5, raster x1=5253>5252; benchmark cũ không hit vì k=4) → clamp `raster_box` về biên target trong planner (box liên tục toán học luôn ⊂ [0,target], không mất nội dung); artifacts regenerate: `comparison.json` v2 (legacy 56 tile/203,702,736 px; experimental 97 tile/250,295,378 px; coverage 100%; coords 49 tile 0 lỗi). Bằng chứng: `data/benchmarks/phase02-sanity20/review-checks/` | Thông báo review của người dùng (18/12/2026) + kết quả verification trong repo | 18/12/2026 |
| C27 | **Phase 02 ĐÃ DUYỆT và đóng** bởi người dùng (18/12/2026): review fixes dưới C26 + deviations D1–D3 được acceptance chính thức. Checkpoint commit gộp nền tảng Phase 01 (chưa từng commit) + Phase 02 theo danh sách file đã duyệt: `core/aero/`, `tools/aero_profile.py`, `tests/test_aero_*.py`, `docs/ocr/`; loại trừ harness Phase 00B (`benchmarks/`, `tools/bench_ocr.py`, `tests/test_bench_ocr.py` — commit riêng sau) và `data/` (gitignore: corpus, GT drafts, benchmark artifacts). **Phase 03 (Multi-Model Text Detection) được authorization** với phạm vi nghiêm ngặt: không recognition/arbitration/reconstruction/LLM, không tự cài dependency, không tự download checkpoint, không sửa legacy OCR, không activation production, không full-corpus benchmark; primary PP-OCRv5 detection-only từ checkpoint local đã cache; secondary (CRAFT/DBNet++) chỉ feasibility + approval request nếu thiếu deps/checkpoint; báo cáo trung thực "primary-only" nếu secondary chưa chạy được | Thông báo authorization của người dùng trong phiên làm việc (18/12/2026) | 18/12/2026 |
| C28 | **Nền tảng detection Phase 03 (probe thật + kiến trúc adapter)**: (1) Entry point = `paddleocr.TextDetection` — public API top-level, detection-only, không khởi tạo rec; KHÔNG dùng private PaddleX internals. (2) Probe runtime paddleocr 3.7.0/paddlex 3.7.2 (`.opencode/tmp/paddle_probe*.py`): KHÔNG expose raw probability map → `raw_access: "engine-filtered"` là giới hạn trung thực bắt buộc (giải O10); điểm confidence có sẵn (`dt_scores` 0.90–0.98); polygon output theo không gian ảnh INPUT (engine resize nội bộ rồi tự rescale về — verify resize-invariant: cùng polygon lệch ±1% giữa limit_side_len 600 vs 2400); ảnh trống → 0 detections không lỗi; **PIL bị paddlex bỏ qua âm thầm** ("Not supported input data type... ignored") → contract `DetectorInput` chỉ nhận ndarray uint8 RGB. (3) Adapter `PaddlePPDetAdapter` (`core/aero/det_paddle_ppocr.py`): chỉ dùng checkpoint đã cache `PP-OCRv5_server_det` (pre-check thư mục cache, không tự download — lỗi `checkpoint_not_cached` tường minh); `limit_side_len=2400`/`limit_type="max"` LUÔN truyền tường minh vì default model (DetResizeForTest resize_long=960) sẽ âm thầm downscale tile; default engine đã verify từ inference.yml checkpoint: thresh=0.3, box_thresh=0.6, unclip_ratio=1.5. torch import trước paddle (workaround libiomp5md.dll, tiền lệ `core/ocr/paddle_engine.py:15-21`) bên trong lazy import. (4) Polygon float ánh xạ về source bằng **EXIF inverse liên tục** (`TransformChain.exif_normalize(...).point_inverse`), đã test khớp `CoordinateMapper` integer tại tâm pixel cả 8 chiều EXIF — không tạo hệ tọa độ thứ hai (tiếp nối D2/C26). (5) Ngân sách: HARD = `max_tiles_per_image` (chỉ tính tile chạy engine thật — cache hit miễn phí, tài liệu hóa) + `max_inference_calls`, kiểm tra TRƯỚC khi launch batch; ADVISORY = thời gian; mọi batch fail → FAILED, fail một phần → PARTIAL tiếp tục, không exception thoát stage. (6) `DetectorConfig.config_hash` tham gia `detection_cache_key` (6 chiều: image/frame/scale/tile/detector/config) — cache dedup qua nhiều pass với metadata riêng (`EngineDetections.from_cache`). | Probe runtime + implement Phase 03 (`core/aero/detection.py`, `detectors.py`, `det_paddle_ppocr.py`, `detect_stage.py`, `inference_cache.py`) theo spec Phase 03 §3–§5 + C27 scope | 18/12/2026 |
| C29 | **Policy test cô lập Phase 03 (thay regex bằng AST)**: `tests/test_aero_controller.py::IsolationTests` quét AST `core/aero/*.py` — cấm import legacy root (`app`, `pipeline`, `ocr_router`, `vietocr`, `core.ocr|processing|pipeline|agents`); `paddle`/`paddleocr` chỉ được phép trong allowlist `{"det_paddle_ppocr.py"}` và chỉ qua LAZY import (không top-level). Lý do đổi: regex cũ false-positive trên prose tiếng Việt trong docstring ("import paddle lỗi"). Adapter vẫn cô lập tuyệt đối — không adapter nào được gọi từ stage khác ngoài qua registry interface. | Implement Phase 03 Task 10; suite **446/446 OK** | 18/12/2026 |

## 2. Đề xuất nhưng chưa verify (proposed, unverified)

| # | Đề xuất | Tại sao chưa chốt | Việc để chốt |
|---|---|---|---|
| P1 | PP-OCRv5_server_det làm primary detector | ~~chưa verify~~ **ĐÃ VERIFY 18/12/2026 (C28)**: probe public API detection-only + adapter `PaddlePPDetAdapter` chạy thật CPU/GPU, 446/446 tests | Giữ ghi nhận: checkpoint chỉ dùng bản đã cache; đổi model → approval mới |
| P2 | CRAFT làm secondary detector | [verified] KHÔNG feasible offline: paddlex 3.7.2 không có code CRAFT; repo không có onnxruntime (chỉ opencv/torch-cpu); chưa chọn implementation | Approval deps (A4) + benchmark riêng (rules 4.1) — feasibility evidence Phase 03 Task 8 |
| P3 | DBNet++ làm benchmark alternative | [verified] KHÔNG feasible offline: paddlex 3.7.2 text_detection chỉ có kiến trúc DBNet (pp_ocrv5_mobile/server + pp_ocrv6_small/medium) — KHÔNG có implementation DBNet++; checkpoint chưa cache | Approval checkpoint + implementation (A5) — feasibility evidence Phase 03 Task 8 |
| P4 | VietOCR 0.3.13 làm rec candidate | Installed nhưng undeclared; giá trị chưa từng A/B trong repo (AUDIT §10.2 mở) | A/B vietocr-on vs ensemble-only trên corpus có GT |
| P5 | TrOCR/PARSeq experimental | transformers chưa cài; CUDA torch chưa có; VRAM 8 GB chia sẻ với paddle | Quyết định hạ tầng riêng; không đụng tiến trình GPU chung khi chưa đo |
| P6 | Dùng shapely 2.2.0 + pyclipper 1.4.0 + scikit-image 0.26.0 cho geometry/arbitration/morphology | [verified] đã installed trong `.venv-gpu` nhưng undeclared trong pyproject | Ghi nhận dependency thực tế; không cài gì mới |
| P7 | LLM semantic verification ở constrained mode (lexicon sinh ứng viên, LLM chọn) | Mẫu đã duyệt cho semantic_review nhưng chưa áp dụng vào OCR verify | Port pattern + tests; chọn đường sở hữu LLM repair duy nhất (câu hỏi mở O3) |
| P8 | REFACTOR `region_merge.merge_regions` semantics vào arbitration có evidence log (không dùng trực tiếp) | [verified] merge_regions drop rows không before/after | Audit semantics + port có test |
| P9 | Chấp nhận NFC downstream (`normalize_record`) là lossless-with-log thay vì sửa module | [verified] NFC rewrite vô điều kiện (`unicode_normalizer.py:15-28`); sửa module vi phạm constraint | Approval người (X2) |
| P10 | Mutation-guard hook một điểm tại seam fill_silver + content_hash detection | Thiết kế mới, chưa có code | Approval touchpoint ngoài `core/aero/` (rules 3.9) |
| P11 | ε thresholds (baseline/gap/layout) hiệu chuẩn từ phân bố corpus | Chưa có dữ liệu calibration; không được bịa số | Calibration run trên sanity-20/full corpus (Phase 01/05) |
| P12 | Confidence calibration isotonic/Platt per-engine | Cần GT + dữ liệu (engine, raw, correctness) | Annotation GT xong mới thu thập được |
| P13 | Scale pyramid + overlap geometry mới thay TILE=2400/STRIDE=2160 legacy | Legacy geometry là điểm neo tương thích; pyramid chưa validate | Property tests + brotex.jpg integration |
| P14 | Cache detect/rec kết quả theo (image hash, region hash, model card, config) | Chưa đo hit-rate/lợi ích | Prototype + đo trong Phase 11 |
| P15 | Denoise chỉ bật theo profile, không mặc định, không trên drawing-like | Verdict lịch sử: loại cho CAD (memory `ocr-denoise-ab-test`) | Giữ policy; không re-add mặc định không có A/B mới |
| P16 | Bucket text-presence (`likely/possible/unlikely`) + `quality_confidence` của ImageProfile | **PENDING CALIBRATION** — chưa được gán số/ngưỡng (spec Phase 01 §5: calibration trên phân bố corpus là bước bắt buộc; C23) | Phân bố metric đã ghi tại `data/benchmarks/phase01-sanity20/report.json` làm dữ liệu calibration; cần thêm corpus lớn hơn + đánh giá mắt của người |

## 3. Câu hỏi kỹ thuật chưa giải quyết (unresolved)

Kế thừa từ AUDIT §10 (vẫn mở tại thời điểm viết spec):

- **O1. PaddleX public rec API**: paddleocr 3.7 có expose recognition-only qua
  API công khai thay `paddlex_pipeline._pipeline.text_rec_model` (D6) không?
  Cần runtime probe — ngoài phạm vi spec.
- **O2. Giá trị hybrid VietOCR**: active trong GUI runs nhưng chưa từng A/B
  chống ensemble-only.
- **O3. Ba đường LLM repair** (`ocr_diacritic` in-process, `vlm_reader`
  corrections, agents `spell`): đường nào sở hữu trong V2?
- **O4. Reading order >80 rows**: corpus có layout multi-column thật không
  (quyết định đầu tư layout model của Phase 10)? Cần corpus inspection.
- **O5. Bundled-runtime OCR**: có còn là yêu cầu sản phẩm Tesseract-only, hay
  V2 được ship models vào bundle?
- **O6. `content_no_marks`**: xác nhận field bổ sung là hành vi dụng ý và
  downstream search có dùng không.
- **O7. VRAM budget 3 instance PaddleOCR** trên card 8 GB: chưa đo trong repo;
  engine-pool Phase 07/11 cần số này.
- **O8. `--ocr-min-confidence` 0.85 hardcoded** (`pipeline.py:799`): V2 có
  exposure UI không, hay 0.85 là quyết định sản phẩm chốt?
- **O9. Privacy/licensing golden set**: corpus `server test` là tài liệu khách
  hàng; quy tắc lưu trữ GT/manifest cần xác nhận trước khi commit (kể cả hash).

Mới từ Phase 00C:

- **O10. Public detection access (X1)**: ~~paddleocr 3.7 cho phép truy detection
  map/boxes TRƯỚC bộ lọc confidence nội bộ không?~~ **ĐÃ TRẢ LỜI bằng probe
  (18/12/2026, C28)**: paddleocr 3.7.0 KHÔNG expose raw probability map qua
  public API (`TextDetResult` chỉ có `dt_polys`/`dt_scores` đã lọc theo
  thresh/box_thresh của engine) → giới hạn `raw_access:"engine-filtered"` là
  chấp nhận và được tài liệu hóa trong `DetectorCapabilities`; quyết định pin
  phiên bản engine để tránh drift: ghim paddleocr 3.7.0 trong `.venv-gpu`
  hiện tại (không nâng cấp tự do trong Phase 03).
- **O11. Guard-hook touchpoint (X2/X3)**: người sở hữu hệ chuyển đổi duyệt
  sửa một điểm tại seam fill_silver (ghi `provenance.downstream_edit`) không?
  Không duyệt thì cơ chế chỉ còn hash-mismatch detection (báo cáo, không chặn).
- **O12. SigLIP không-dependency alternative**: Ollama vision hint có đủ cho
  routing mục đích không, hay cần transformers (approval deps)?
  *(Phase 01: SigLIP trì hoãn — C22; câu hỏi này vẫn mở cho phase sau, chưa
  có quyết định thay thế.)*
- **O13. Empty-output 6 mục sanity-20**: sau GT annotation, bao nhiêu là ảnh
  không chữ thật (đúng kỳ vọng ảnh công trình) vs OCR miss? Chưa biết — không
  được suy từ kết quả OCR.

## 4. Cần phê duyệt con người (pending approval)

| # | Hạng mục | Loại | Ghi chú |
|---|---|---|---|
| A1 | Phê duyệt MASTER_SPEC + 4 tài liệu kèm theo (Phase 00C) | Spec | **ĐÃ DUYỆT 18/12/2026 kèm 7 amendments (C15–C21)** |
| A2 | Chạy baseline legs CPU/GPU full-corpus (LEGACY_BASELINE.md §2) | Benchmark | Leg CPU ước tính hàng chục giờ — chưa khởi động |
| A3 | GT annotation cho sanity-20 (20 mục, 6 empty ưu tiên) | Dữ liệu | Mở khóa accuracy leg + calibration |
| A4 | Dependency mới: transformers (SigLIP/TrOCR/PARSeq), onnxruntime (CRAFT), CUDA torch | Dependency | Rules 4.1–4.3; từng cái một, kèm benchmark kế hoạch. **Evidence Phase 03 Task 8 (18/12/2026)**: CRAFT không feasible offline — paddlex 3.7.2 không có code CRAFT + không có onnxruntime trong `.venv-gpu` |
| A5 | Model checkpoints mới tải về (CRAFT/DBNet++/TrOCR/PARSeq weights) | Dependency | Xác minh license + kích thước + cache ngoài repo. **Evidence Phase 03 Task 8**: DBNet++ không feasible offline — paddlex 3.7.2 text_detection chỉ có DBNet (pp_ocrv5/pp_ocrv6 families), không có DBNet++ implementation; cần approval cả dependency lẫn checkpoint |
| A6 | Mutation-guard touchpoint ngoài `core/aero/` (O11) | Code | Một điểm tại seam fill_silver |
| A7 | Sửa `split_image_ocr_results.mjs` nếu đổi chuỗi coupling B5 | Code | Mặc định: KHÔNG đổi, V2 phát hành chuỗi cũ |
| A8 | Ship V2 models vào bundled runtime (O5) | Sản phẩm | Mặc định: không |
| A9 | Bật default V2 sau A/B sign-off | Sản phẩm | Mặc định: legacy giữ default |
| A10 | Cleanup: xóa GoogleReader, `pipeline/build/lib`, declare/drop vietocr/torch/cv2 | Code | Separate commits, sau V2 parity (AUDIT §9.6) |
| A11 | Privacy quy tắc lưu GT/manifest/evidence packs (O9) | Dữ liệu | Trước khi thu GT |

## C30 ? Phase 03 approval and Phase 04 authorization (18/12/2026)

User approved **Primary Detection Completed — Secondary Detectors Pending**, with
preflight fixes before the Phase 03 checkpoint. Phase 04 is authorized; Phase 05
requires a later human review. No roadmap phases added. CRAFT/DBNet++ remain
pending A4/A5. Authorized external touchpoints: tests, CLI tools, OCR docs.

Preflight corrects candidate/tile boundary semantics, failed-inference budget
accounting, default adapter registration, empty scale filtering, generator error
translation, actual pixel/cache identity, checkpoint hashing and effective adapter
configuration. Unknown checkpoint identities are scoped to a loaded adapter session.
Existing historical artifacts retain their null checkpoint identity; no retrospective
hash claim. Derived boundary-only artifacts are in `data/benchmarks/phase03-preflight/`.
Coordinate chain: input tile -> inverse crop/resize -> normalized -> inverse EXIF
-> source, continuous pixel edges. Raster crop origin is authoritative.

## C31 - Detection Arbitration (18/12/2026, implementation pending human review)

Phase 03 checkpoint ec0ef80. Use installed Shapely STRtree and source polygons
for Phase 04. Require pairwise duplicate agreement throughout each group. Preserve
conflicts, originals, alternatives and incomplete coverage. No calibrated score or
secondary inference. Provisional values, synthetic verification and replay results
are documented in PHASE04_REPORT.md. Offline CLI measures arbitration separately
from the legacy OCR harness, as requested. Phase 05 remains closed pending review.
