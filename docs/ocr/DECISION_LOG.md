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

## C32 — Phase 04 approved and Phase 05 implemented, 18/12/2026

User approved Phase 04. Checkpoint 1f2c181 followed 476 passing tests.
Phase 05 uses representative pairs, preserves alternative observations and
separated child hypotheses, and allows bounded crop extension from verified
source strips. Synthetic defaults remain uncalibrated. See PHASE05_REPORT.md
for thresholds, limitations and geometry versus pixel replay. 491 tests passed.
No secondary detector activation. Phase 06 awaits human review.

## C33 — Phase 07 Multi-Engine Recognition implemented, 18/12/2026 (awaiting human review)

Probe O1 resolved: `paddleocr.TextRecognition` is the public rec-only API
(cached `latin_PP-OCRv5_mobile_rec` / `PP-OCRv5_server_rec`, ndarray list
input, PIL silently ignored). Phase 07 adds `core/aero/recognition.py`,
`rec_adapters.py`, `rec_paddle.py`, `rec_tesseract.py`, `rec_stage.py`,
`textutil.py`, controller `detect_and_recognize`, CLI `tools/aero_recognize.py`
(recognize / recognize-replay / recognize-manifest) and the VietOCR plug-in
`tools/aero_rec_vietocr.py` (default OFF, pending P4/P5 + A4).

Key decisions: (1) PADDLE_ALLOWLIST extended with `rec_paddle.py` under the
Phase 03 lazy-wrapper policy; `vietocr` import stays outside `core/aero` per
isolation C29, so the VietOCR adapter is injected via the `adapters` dict.
(2) Agreement uses new `skeleton_distance` (unit-cost on folded text), not
legacy `folded_distance` (0.25/diacritic char makes same-skeleton texts never
0); legacy-compatible `folded_distance` kept and verified against
`correction_rules.distance` on 400 random samples. (3) Empty-text engine
rungs create no candidate — only event + region reason; adaptive ladder
continues. (4) Tesseract default `minimum=0.0` (no silent filtering, unlike
legacy 0.65), psm 7, thin port without `core.ocr` import. (5) Hard budget cut
mid-region before any evidence marks the region `budget_skipped`, not
`unreadable`; cache hits do not consume `max_inference_calls`. (6) latin
mobile rec may return uppercase text ("KET CAU"); raw engine output is
preserved verbatim. All `confidence_calibrated` remain null pending GT
calibration (A3); CER/WER null until verified GT. 80 tests passed (66 unit +
11 real-engine + 3 isolation). Post-review CLI fixes during operator
verification: recognize-manifest missing `--policy` attribute (getattr
guard), engine summary `dict(str)` crash, and early-return paths returning
`report=None` crashing `to_dict()` — stage now always emits a
zero-initialized RecExecutionReport (regression test added). Benchmark
sanity-20 not run by agent — operator verifies. Phase 08 awaits human
review.

## C34 — Phase 08 Text Quality & Semantic Verification implemented, 18/12/2026 (awaiting human review)

Phase 08 adds a MINIMAL verification subsystem that consumes Phase 07
`RecognitionResult` without mutating it (raw text/alternatives preserved
verbatim). New: `core/aero/verify_gates.py`, `core/aero/verification.py`,
`core/aero/verify_stage.py`, controller `detect_and_verify`, CLI
`tools/aero_verify.py` (verify / verify-replay). Operator scope for this
phase: no LLM, no new deps, no confidence fabrication, no legacy edits, no
production activation, do NOT implement Phase 09.

Key decisions: (1) Status tiers — `verified` ONLY from an independent
cross-engine re-read of the candidate's own variant buffer (evidence kind
`reread_crop`) that either matches verbatim or applies a change passing
`check_diacritic`/`check_fill` with all protected values preserved;
engine agreement (Phase 07) OR dictionary match alone can NEVER promote to
`verified`. `inferred` = gated proposal (dictionary/vote/NFC) or
cross-engine corroboration without image evidence. `unresolved` =
unresolved conflict, rejected proposal, protected token touched,
garbage/suspicious flags, or no evidence at all. (2) Isolation C29 — every
gate is a PURE PORT in `verify_gates.py`; no import of `core.ocr`/
`core.processing`/`core.ai`; parity is enforced by tests that DO import
legacy (tests are exempt) and compare on ~45×~45 Vietnamese/technical
strings for every gate, plus verbatim regex-pattern equality and set
equality for TERMS/`_PLAIN_ONLY`/drawing TERMS. (3) The legacy gates carry
a known ordering quirk preserved on purpose: `check_diacritic` tests
skeleton BEFORE digits, so a digit change yields "Đổi skeleton…", and
"Đổi số" is only reachable via `check_fill`; documented, not "fixed".
(4) Dictionary is read as a DATA file (`correction_dictionary.json`, 80
terms + 28 verified_exceptions) by path — not imported; `known_good` =
drawing-TERMS tokens + exception values, mirroring legacy `_KNOWN_GOOD`
(veto on "fixing" already-correct drawing text). Dictionary proposals are
same-skeleton diacritic fixes only; `_PLAIN_ONLY` ("TƯ") rule kept.
(5) A protected-token change is demoted to `review_required` EVEN WITH
re-read image evidence (conservative; the CUÓN/CUỐN lesson) — protected
preservation is verbatim substring (x≠X counts as touched). (6)
`vote_candidates` is a minimal `merge_line` port WITHOUT `dictionary_fix`
/`merge_small` inside (the stage runs the dictionary separately); votes
only ever emit proposals, never verify. (7) Raw text immutability, no
synthesized text for empty recognition, deterministic output (no
timestamps; `proposal_id` = sha256 of content), `llm_calls` hard-forced to
0 (semantic LLM gate deferred — O3 ownership undecided; spec marks it
MANDATORY but operator scope for Phase 08 is minimal — recorded here).
(8) State propagation on empty verification (fixed during review):
`verify_regions` originally returned `not_applicable` whenever it had 0
candidates, EVEN when the upstream `RecognitionResult.state` was `failed`
(missing file / no available engine) — masking the real error and
inconsistent with `rec_stage.recognize_regions` (Phase 07 propagates
`failed`/`not_applicable`). Added `_no_verification_state`: upstream
`failed` ⇒ verification `failed` (CLI rc=1, event level ERROR);
upstream `not_applicable` (EMF/vector) or success/partial-with-no-text ⇒
`not_applicable`. Smoke: `verify "missing.jpg"` → `failed`/rc=1 (was
`not_applicable`/rc=0).

Tests: 64/64 new OK (41 gates parity+feature, 23 stage orchestration incl.
3 state-propagation regressions); all 66 Phase 07 unit + 3 isolation still
pass (no Phase 07 logic changed).
verify-replay smoke over the REAL Phase 07 sanity-20 benchmark artifacts
(60 files, 0 crash) reproduces Phase 07 candidate counts exactly
(245 primary_only / 269 adaptive / 486 bounded_compare) with verified=0 by
design (replay has no pixels → no re-read). Real-`verify` evidence (image
re-read) awaits operator run. Benchmark not run by agent. Phase 09 not
implemented. Phase 08 awaits human review.

## C35 — Phase 09 Occlusion & Missing Text Analysis implemented, 18/12/2026 (awaiting human review)

Phase 09 adds a MINIMAL bounded recovery subsystem consuming unresolved
evidence from Phases 06/07/08 without mutating any upstream payload (raw
texts preserved; recovery candidates are additions with provenance). New:
`core/aero/recovery.py`, `core/aero/recovery_stage.py`, controller
`detect_and_recover`, CLI `tools/aero_recover.py` (recover / recover-replay).
Operator scope: small implementation, no new dependencies, no model
downloads, no LLM calls, no generative inpainting, no fabricated text, no
legacy changes, no production activation, no full regression/benchmark runs.

Key decisions: (1) Classification taxonomy (5 + unknown, definitions written
in `recovery.py`): `detector_omission` ONLY from explicit gap hints — NEVER
inferred from empty detection (X7: empty output ≠ no-text; the
`empty_detection` signal carries `expected_text=None` — the spec schema says
bool, `None` is the honest value, recorded here — classification unknown,
disposition review_required, event `empty_detection_not_confirmed_missing`);
`boundary_clipping` from the Phase 06 `clipped` flag or geometry within
`margin_px`; `opaque_occlusion` = crop fully uniform; `partial_occlusion` =
mixed uniform/ink quadrants; `blur_loss` = ink present but low local
sharpness. Thresholds MIRROR established Phase 06 conventions
(`blank_range=3`, `blur_limit=90`) as constants in `recovery.py` (numpy-only
import) — parity asserted by
`test_thresholds_mirror_phase06_config`, no new fabricated thresholds.
Deterministic rule order: clipping (geometry) → opaque (ptp) → partial
(quadrants) → blur (laplacian) → unknown. (2) Recovery candidate states per
Amendment 3: `verified` ONLY via an injected `reverify` (Phase 08 verify)
returning verified for that candidate; default `reverify=None` ⇒ candidates
stop at `inferred` (pixel-grounded, event `reverify_unavailable`). Contextual
reconstruction deliberately NOT implemented (fabrication risk — recorded in
LIMITATIONS + uncertainty); methods are redetection and variant retry, both
requiring real pixels. No text is synthesized when engines return None or
empty. (3) Opaque occlusion never gets a "see-through" recovery (spec §15) —
ledger outcome `no_recovery_opaque`, disposition `no_recovery`. (4) Retries
reuse EXISTING stages only: variant retry over Phase 06 buffers EXCLUDING
variant_refs already tried (from Phase 07 candidates), local redetection =
crop source pixels ± `redetect_margin_px` → detector pool → map polygons back
to global coords. Hard budgets in `RecoveryOptions` (max_gap_signals=8,
max_redetections=4, max_recognitions=8, max_reverify_calls=4) with events
`recovery_budget_exhausted`/`recovery_gap_cap_reached` — no retry loops;
un-attempted gaps are recorded review_required (spec §10: valid result).
(5) State propagation (Phase 08 lesson applied preemptively): upstream
`failed` ⇒ recovery `failed` (rc=1); upstream `not_applicable` ⇒
`not_applicable`; `partial` on budget exhaustion, gap cap, missing pixels
(`no_pixels` ledger outcome), reverify error, or upstream partial. Honest
review_required gaps alone still yield `success`. (6) Ledger records EVERY
attempt including failures; inputs immutable (deepcopy-compared in tests);
output deterministic (no timestamps); `llm_calls_used=0` fixed. (7) Fixed
during review: refined classification (pixels/geometry) was used internally
but gaps still reported the original `unknown` — added `refined{}` map and
`_gap_dict(..., refined=...)`; the opaque test caught the bug.

Tests: 50/50 new OK (`tests/test_aero_recovery.py` — the 9 operator groups:
recoverable clipping via redetection, missed-region retry from gap hints,
unreadable variant retry excluding already-tried refs, real occlusion →
no_recovery, missing source pixels → no_pixels/review, no-fabrication incl.
verified-only-via-reverify + reverify error/unresolved/budget-0, hard budget
enforcement, evidence preservation + ledger provenance, deterministic
double-run; plus threshold parity, state propagation, empty-detection X7,
CLI replay). Full unit suite 180/180 OK (66 P07 + 64 P08 + 50 P09);
isolation 3/3 OK (AST scan auto-covers the new modules — no legacy imports).
Offline recover-replay smoke over the REAL Phase 07 sanity-20 artifacts
(mode_adaptive, 20 files via verify-replay): 0 crash; recover states 12
partial / 3 failed (propagated) / 5 not_applicable; 250 gaps review_required,
0 recovery candidates (replay has no pixels — correct by design). Real
`recover` evidence (redetection/variant retry on real engines) awaits
operator run. Benchmark/full regression not run by agent. Phase 10 not
implemented. Phase 09 awaits human review.

## C36 — Phase 10 Global Controller & Layout implemented, 18/12/2026 (awaiting human review)

Phase 10 unifies Phases 01–09 behind ONE explicit controller entry point
(`controller.run_ocr`) with a documented state machine (ARCHITECTURE §4),
global HARD budgets, boundary-only cancel/timeout, verified-text protection
and minimal UNCALIBRATED geometry layout. New: `core/aero/layout.py`, CLI
`tools/aero_controller.py` (run / run-manifest); edited: `controller.py`
(run_ocr + ControllerOptions/ControllerResult), `budgets.py` (GlobalBudgets +
apply_global_budgets), `types.py` (ProcessingState += ABORTED/DEGRADED/
LEGACY_HANDOFF; AeroConfig += level_cap), `recovery_stage.py` (reverify
wiring). Operator scope: small implementation, no new dependencies, no new
models, no LLM calls, no legacy changes, no production activation, no
Phase 11, no full regression/benchmark runs (operator verifies).

Key decisions:

1. Layout is a FLAT module (`core/aero/layout.py`), not the spec's
   `stages/layout.py` — repo has no `stages/` package for Phase 06+ (flat
   `recovery.py`/`preprocessing.py` pattern). Pure geometry, deterministic,
   never raises on valid input; controller wraps in try/except → semantic
   fallback (spec §10). Columns forced only on clear gaps (centroid gap ≥
   max(min_col_gap_px, 2.0×median width) AND ≥ 1.2×that threshold, ≥2
   regions/column, ≥4 regions total); thin/weak gaps → no forcing +
   `columns_ambiguous` uncertainty. All parameters uncalibrated (P12) —
   `layout_uncalibrated(P12)` always in uncertainty; drawing suspicion and
   caption handling are FLAGS only, table structure out of scope (spec §5/§15).
2. `GlobalBudgets` are COUNTS (inference calls, recovery attempts, pixels
   for optional consumers, stage_attempts_limit) — time stays ADVISORY
   (BudgetLedger) per spec §8/§9. `apply_global_budgets` shrinks RECOVERY
   first and never starves recognition: recognition takes its share (or the
   whole cap, creating a `RecognitionBudget` if none exists), recovery gets
   the remainder (0 when recognition is unlimited). `stage_attempts_limit=1`
   default ⇒ controller never retries a stage (anti-retry-loop); a raised
   stage is reported, not silently retried. Pixel budget: planning-level
   enforcement already exists in `resolution.py`; controller only gates the
   OPTIONAL consumer (recovery redetection) and reports consumption.
3. Row schema (B.3 states): one row per recognized region consensus +
   recovery candidates (verified/inferred only — review_required stays a
   gap, not a row). Text verbatim; proposals live in `alternatives` (never
   applied — D13); verified rows are never overwritten (garbage flags are
   added, state kept + `garbage_flagged_verified_kept`); non-verified
   garbage/empty → review_required. Duplicate (region, text) recovery
   candidates are suppressed with an event. Region-level duplicates from
   tile-overlap artifacts are NOT merged (arbitration's job — limitation).
4. Reverify wiring closes the Phase 09 CLI limitation (C35): recovery_stage
   now records resolvable `buffer_ref` per candidate (variant key, or
   `recover:{signal_id}` for redetection crops registered in a LOCAL
   `buffers_ext` copy — caller dict untouched) and the reverify payload
   carries `_reverify_buffers`. The controller builds the reverify closure
   (from injected `verify_fn` or `verify_regions` + adapters) so
   recovery candidates CAN reach `verified` via cross-engine re-read
   (Amendment 3) in the full-chain CLI. No adapters/no verify_fn ⇒
   `reverify_unavailable` event, candidates stay inferred.
5. Boundaries: cancel (duck-typed `is_set()`/callable) and advisory-timeout
   are checked ONLY at stage boundaries (spec §8) — never mid-stage. Cancel
   ⇒ ABORTED with best-so-far rows packed; timeout ⇒ DEGRADED (skip
   verify/recovery, semantic order). Upstream failed/not_applicable
   propagates with zero fabricated rows. LEGACY_HANDOFF exists as a state
   member only (Phase 11 CompatAdapter seam — Phase 10 never imports legacy;
   isolation AST scan still 3/3).
6. Evidence pack (B.4) is metadata-only by default (Amendment 7):
   `final_rows_meta` with `text_sha256` (full rows only when
   `persist_content=True`). Hashes via `sha256_json` EXCLUDE latency/
   timestamps (transitions projection) ⇒ stable across runs; transitions
   keep `latency_ms` for observability. Stage events (recognition/verify/
   recovery AeroEvents) are merged into ControllerResult.events — complete
   evidence, originals untouched. Level escalation deferred (no calibration):
   `level_cap` recorded + `level_cap_recorded` event only.

Tests: `tests/test_aero_layout.py` (17) + `tests/test_aero_controller_full.py`
(48) = 65 new OK covering the operator groups (stage routing incl.
propagation + injected-prepared failed state; stage_attempts_limit 1-vs-2;
global budgets shrink/creation/pixel gate; reverify payload contract +
availability; verified protection + alternatives + duplicate suppression +
empty text; coordinate consistency incl. parts-fallback and no-geometry
last; multi-column order + ambiguous layout through the controller;
cancel/timeout boundaries; determinism + hash-excludes-latency; input
immutability + metadata-only pack; unreadable ≠ row). Full unit suite
267/267 OK (180 prior + 65 new + 22 test_aero_controller); isolation 3/3 OK
in `.venv-gpu`. Single-image real-engine CLI smoke (1 CAD image,
`--no-redetect`): state=partial (honest), 16 rows incl. 1 real `verified`
via cross-engine re-read, 6 transitions complete, layout
global_lines_yx + uncalibrated flag, pixel consumption reported, stage
events merged. `run-manifest` benchmark NOT run by agent (operator only).
Phase 10 awaits human review.

## C37 — Language routing integration (vi → VietOCR, còn lại → Tesseract), 18/12/2026

Operator policy after the A/B verdict (C36-era A/B on 2 GT images): integrate
engine selection INTO the pipeline — Vietnamese regions read by the diacritic
engine (VietOCR), everything else by Tesseract. Implemented as POST-CONSENSUS
language routing, default OFF, CLI `--language-routing`.

Key decisions:

1. Probe = `routing_probe_engine` (default `vietocr_rec`) because paddle rec
   STRIPS diacritics ('Ca lưi chng mui') — language detection on its output is
   unreliable (legacy `_language` needs marks/phrases). VietOCR restores marks,
   so `core/aero/langdetect.py` (faithful port of legacy
   `hybrid_review._language`: combining marks/đ ⇒ vie; plain `_VIETNAMESE`
   phrases ⇒ vie; ≥2 `_ENGLISH` words ⇒ eng; else None) runs on VIETOCR text.
2. Routing engines are NOT in the ladder pool: `route_engine`/`route_run`
   closures in `rec_stage` init them lazily from the injected `adapters` dict
   (caller owns), reuse the SAME cache-key + hard-budget + empty-text semantics
   as the ladder (routed inferences count against `max_inference_calls`), and
   run at most once per region AFTER consensus.
3. Merge rule: routed RecCandidate becomes the region consensus
   (`RegionSummary.consensus_id` swapped, `routed_from` records the superseded
   id); the first-pass candidate STAYS in `result.candidates` and the
   controller's `build_rows` puts its text into the row `alternatives`
   (gate `language_routing`) — evidence preserved, D13 honoured. Missing
   adapter / probe failure / budget exhaustion ⇒ consensus kept + one-time
   `language_routing_unavailable` / `language_routing_skipped` events (no
   guessing).
4. Two honesty guards on every swap: `digit_mismatch_routed_firstpass`
   (digit sequences differ — caught real regressions 1870→1876, 20→I) and
   `word_mismatch_routed_firstpass` (skeleton differs after fold + whitespace
   strip — caught RAY→TRAY, LUÓI→LƯỚI; spacing-only differences like '/ m2'
   vs '/m2' are NOT word mismatches). Guards only record reasons/events; the
   verification stage still decides final row state. TONE-ONLY regressions
   (THANH KÉO→THANH KẾO) are NOT catchable by these guards — documented
   limitation, needs the dictionary/LLM gate (O3).
5. `RecognitionOptions` += `language_routing` (False),
   `routing_probe_engine="vietocr_rec"`, `routing_nonvi_engine="tesseract_rec"`;
   `RegionSummary.routed_from: tuple = ()` (+to_dict). CLI adds the engines to
   the injected adapter pool when the flag is on.

Tests: `tests/test_aero_language_routing.py` (17) — detect_language units incl.
the no-diacritics limitation; vi/non-vi routing; disabled keeps primary;
missing probe keeps consensus + event; digit + word mismatch flags;
diacritic-only difference NOT flagged; budget exhaustion skips routing;
probe empty falls to non-vi; controller row carries first-pass in
alternatives. Full unit suite 284/284 OK; isolation 3/3 OK.

Real-engine runs (`--language-routing`, artifacts `p10_cad_routing.json`,
`p10_baogia_routing.json` under `data/verify/`): quotation GT 59/59 fragments,
0 digit errors, vi rows with full diacritics ('Cửa lưới chống muỗi Minh Trâm',
'480.000 đ/m2 (Dưới 1m2: 460.000 đ/ bộ)'), non-vi rows clean via Tesseract
('website : cuachongmuoi.info' verified); 106/120 rows review_required because
cross-engine re-reads disagree (honest, noisy). CAD: label diacritics fixed
('RAY NHÔM TRÊN', 'LƯỚI NHỰA XÉP') but VietOCR introduced regressions
('THANH KẾO', 'TRAY NHÔM DƯỚI', '1870'→'1876' via Tesseract) — all skeleton-
level ones flagged by the guards, first-pass preserved in alternatives; the
tone-only 'THANH KẾO' case remains unflagged (limitation above). Rotated-text
misses ('2400' left, right vertical label) persist in all engines — detection/
rotation issue, engine-independent.

## C38 — Rectify-first ladder for measured tilted regions (deskew-first), 18/12/2026

**Context.** Operator test on a site photo (`06.Hien trang/DSC_8714.jpg`,
text tilted ~8–10°, low contrast) produced garbage rows (`SN`, `Strammers`,
`CONG TYGOPHA MAY DIN SA GON`). Diagnosis (`.opencode/tmp/photo_diag2.py`)
showed the rectify machinery ALREADY exists in Phase 06: `preprocessing.route()`
yields `deskew`/`rectify` variants when `|orientation_deg| >= skew_deg` (2°),
and the decisions dump confirms `deskew kept inclined_major_axis` on every
label region. The failure is downstream: `rec_stage.ladder_for()` puts
`original` first and `POLICY_ADAPTIVE` escalation STOPS at the first
acceptable rung (`acceptable()` = non-empty text, `retry_below_confidence`
default None). A poor read of the tilted original therefore blocks the deskew
rung from ever running — the rectified evidence is computed but never read.

**Decision.** One measured-angle rule, no per-case branches: when the first
variant (`original`) has measured tilt `|orientation_deg| >=
deskew_first_angle_deg` (new `RecognitionOptions` field, default 2.0, `None`
disables) and a `deskew`/`rectify` variant with a buffer exists, `ladder_for`
moves that rectified variant to the front. Deterministic; straight documents
(|angle| < 2°) are untouched; `quality=None` (offline replay) is safe. CLI
adds `--no-deskew-first` for A/B baselines. This is the rec-level half of the
"one algorithm for rotated text" design: the angle is MEASURED per region from
minAreaRect geometry, never enumerated.

**Tests.** `tests/test_aero_rec_stage.py::DeskewFirstTests` (5): tilted
original loses first rung to deskew variant; straight (0.5°) keeps original;
1.5° below threshold keeps original; `deskew_first_angle_deg=None` keeps
original; `quality=None` safe. Full suite 289/289 OK.

**Real-engine runs (deskew-first ON, artifacts under `data/verify/`).**
- CAD `01.Cad/1.jpg` (`p10_cad_df.json`): right vertical label improves from
  `'20'` (conf 0.60, unrotated misread) to `'THANH NHÔM BNG'` — the rectified
  rung now wins. Horizontal rows unchanged in kind.
- Quotation `05.Bao gia/ban-bao-gia-cuoi-luoi.jpg` (`p10_baogia_df.json`):
  comparator summary IDENTICAL to pre-C38 baseline (EXACT 13 / MARKS_LOST 6 /
  CHAR_ERR 2 / FUZZY_HI 28 / FUZZY_MID 10, 0 digit errors) — no regression.
- Photo (`p10_photo_df_result.json`, `p10_photo_df_routing.json`): PARTIAL.
  Routing now reads `HÒ SƠ THIẾT` with full diacritics (was `HO SƠ THIÊT`),
  but the label block stays garbage because its DET boxes MERGE the 3 tilted
  lines into one polygon — deskew fixes the tilt, not the multi-line box
  (rec assumes 1 line/crop). The global +8° experiment proved DET splits the
  lines correctly when the whole image is straightened first.

**Known limitation / next step.** The photo residual is a DETECTION-level
issue: tilted text merges lines at det. Candidate single-algorithm fix:
page-level deskew — estimate dominant tilt from first-pass det polygon angles
(area/score-weighted), and if |θ_dom| ≥ threshold re-run detect+preprocess on
the rotated source, mapping bboxes back for provenance. That requires an
array seam in detect/preprocess (preprocess currently decodes from `path`),
hence deferred pending operator review. Rotational det-ensembling (det on
90°-rotated copies) remains the uniform remedy for det MISSES (e.g. the left
`2400` dimension), separate from this merge issue.

## C39 — Phase 11: AERO integrated behind the legacy OCR contract (opt-in), 18/12/2026

**Context.** Operator approved Phase 11 (Integration & Production Readiness):
make AERO (V2) reachable from the app WITHOUT changing any public seam
(MASTER_SPEC §7, B1–B9) and without activating it by default. Constraints:
minimal diff, no new dependencies, no fabricated metrics, no automatic
production activation, single wiring touchpoint, `core/aero` stays isolated
(no legacy imports), bundled runtime never uses V2 (B9).

**Decision.** Integration lives in a new module `core/aero/compat.py` — the
ONLY place that sees the legacy `ocr` object, and it sees it through
INJECTION: `open_ocr` hands the already-built legacy object (and
`without_accents`) into `build_compat_ocr`; compat never imports
`core.ocr`/`core.processing`, so IsolationTests still hold for the whole
`core/aero` package.

- Flag matrix `resolve_flags`, precedence bundled > kill-switch > stage flags
  > defaults: `SILVER_AERO_ENABLED` (master, default false),
  `SILVER_AERO_LANGUAGE_ROUTING`, `SILVER_AERO_NO_DESKEW`. Kill-switch = flip
  the env var; `build_compat_ocr` then returns the legacy object UNCHANGED
  (identity), so rollback needs no code change.
- Wiring: one lazy, env-gated block at the end of `open_ocr` (the single
  touchpoint). Pipeline adds `--aero` (settings round-trip, sets the env var
  for the OCR subprocess, LLM pattern; never sets it when bundled). Worker
  forwards `--aero`; GUI gets a checkbox, hidden under bundled runtime.
- `LegacyCompatAdapter.image`: runs V2 via `run_ocr` (adaptive, paddle_rec
  primary, tesseract_rec fallback, deskew-first 2°); ANY exception ⇒
  per-image legacy fallback + in-process event (never raises, never loses the
  V2 failure silently). `.emf` and both PDF seams delegate to legacy this
  phase (V2-for-PDF needs an array seam in detect/preprocess — recorded as a
  limitation). Unknown attributes and `no_marks` delegate to legacy.
- `RowMapper.map` reproduces the legacy contract exactly: same row schema,
  same parity filter as `ocr_router` (confidence < minimum or non-alphanumeric
  ⇒ dropped; empty ⇒ `image_reader` emits the B5 string), `content_no_marks`
  via the injected accents function (B6), plus `provenance.aero {state,
  content_hash, evidence_ref}` so V2 rows stay auditable.
- `audit_aero_rows` implements the mutation guard as DETECTION: downstream
  edits of verified rows without `provenance.downstream_edit` produce a hash
  mismatch report (report, not block — no converter redesign).
- IsolationTests change (deliberate, narrow): the legacy scan gains a
  one-entry allowlist (`core/ocr/ocr_router.py`) for the wiring, and a new
  test pins that the touchpoint is exactly one import, LAZY (inside a
  function, ancestor-checked via AST), env-gated and bundled-blocked. Every
  other legacy file remains absolutely forbidden from referencing AERO.

**Tests.** `tests/test_aero_integration.py` (36): flag matrix + precedence,
rollback identity, RowMapper parity/schema/no_marks/empty, mutation
detection + downstream-edit flag, per-image fallback, PDF/EMF delegation,
privacy (events carry no text, no disk writes, `AeroConfig.persist_content`
default False, default runner passes recognition options), wiring
(default→legacy, opt-in→adapter, bundled→legacy). Isolation: +1 new test.
Full AERO suite 326/326 OK. No full regression or benchmarks run (spec:
operator verifies).

**Benchmark tool.** `tools/aero_bench.py run|evaluate`: A/B legacy vs AERO
through the seam — cold/warm latency, RSS delta, coverage, failures,
fallbacks; accuracy ONLY with verified GT (`--gt`), otherwise null with
reason. One-image smoke (NOT a benchmark): legacy 4 rows vs AERO 8 rows,
0 fallbacks; RSS delta ~50MB legacy vs ~851MB AERO — AERO loads additional
pipeline models; recorded as a production consideration.

**Consequences / pending approvals.**
1. Production default stays LEGACY. Flipping the default to V2 requires A/B
   sign-off (baseline legs A2 + GT annotation A3) — not done here.
2. The mutation-guard hook at `fill_silver` (X2/A6/P10) is an external
   touchpoint: approval requested before any code there is touched; detection
   is available now via `audit_aero_rows`.
3. PDF V2 and page-level deskew (C38 residual) both wait on the same array
   seam in detect/preprocess — approval requested, not implemented.
4. Privacy preserved: `persist_content=False` (Amendment 7) is never enabled
   by the adapter; events are in-process metadata only.

## C40 — Small-text-first ladder mechanism (default OFF), 21/12/2026

**Context.** CAD `P051-201B Estella/01.Cad/3.jpg` (operator GT CSV: reference
vs previous vs new) shows labels at ~10–17 px failing badly (`LUCK NMITA`,
`LOCK NGIPA`, `piyoto`) while digits read perfectly. Root cause is the same
structural flaw C38 fixed for tilt: the adaptive ladder stops at the first
*acceptable* rung, and `acceptable()` only rejects empty text / below
`retry_below_confidence` (None = off). An 11 px original read emits
non-empty garbage ⇒ acceptable ⇒ the derived `upscale`/`context*` variants
(the 4× upscales preprocessing already generates for regions under
`small_height=24`) never run.

**Change.** `RecognitionOptions.upscale_first_height_px` (new) +
`rec_stage.ladder_for`: when the first usable variant is `original` with
measured `quality.scale_px` under the threshold and an `upscale`/`context*`
variant has a buffer, the derived variant is placed first — mirroring the
deskew-first block. CLI `--no-upscale-first` for A/B baselines.

**Default OFF, deliberately.** A/B on 3.jpg (same image, same device, one
variable): original-first digits 6/6 correct; upscale-first misread sharp
digits (`1120→1126`, `405→465`) and the hatch-background words stayed dirty
anyway. The mechanism is kept, tested (`SmallTextFirstTests`, 5) and flagged
for A/B on a photo set before any default flip.

**Tests.** `tests/test_aero_rec_stage.py::SmallTextFirstTests` (5): reorder
at 11 px, no reorder at 40 px / at threshold 24 px, disabled keeps original,
no upscale variant falls back to original. Suite 856/856 OK.

## C41 — Digit-safe language routing (unconditional), 21/12/2026

**Context.** Same image, routing-only leg (VietOCR probe, `--language-routing`,
original-first): probe overwrote correct first-pass digits with wrong ones
(`1120→1129`, `965/485/405→a/5`). The existing protection
(`corroborate_letters` + `output_minimum`, rec_stage route block) does block
digit mismatch — but defaults OFF, so the app path published probe digits.

**Change.** In the routing block: when the probe's digit multiset differs
from the first pass (`_digits` compare, C37 helper), the routed candidate is
still created and the `language_routing_digit_mismatch` warning +
`digit_mismatch_routed_firstpass` reason are recorded, but the consensus
stays the first pass — probe text is evidence, never the published row on a
digit conflict. Word/diacritic mismatches still route as before (that is the
point of routing); only the digit axis is made unconditional: digits are
deterministic content, a probe digit error means the probe misread.

**Effect on 3.jpg (one variable vs C40-free baseline leg).** Digits restored
6/6 (`1120, 965, 875, 950, 485, 405`) while routing vi gains kept
(`PPHÒNG NGŨ`, `KHUNG NHÔNG`, `LƯỚI CHỐNG MUỐI TỰ CUỐN`). Artifact:
`data/verify/cad3_c41.json` (vs `cad3_routing_only.json` pre-fix).

**Tests.** `tests/test_aero_language_routing.py::
test_digit_mismatch_keeps_firstpass_consensus` (new); existing
`test_digit_mismatch_flagged`, `test_app_keeps_first_read_for_digit_change_or_below_minimum`
unchanged. Suite 856/856 OK.

**Residual on this file.** Hatch-background 11 px words (`LƯỚI NHỰA`,
`KHUNG NHÔM`, `DÂY KÉO`) remain far from GT at raw-engine level in every leg
tried (paddle original, paddle upscale, VietOCR probe). The operator CSV's
clean `new` column matches the correction-layer quality (lexicon/LLM diacritic
module), not raw OCR — wiring that layer over AERO rows is the proposed next
step, not implemented here.

## C42 — LLM correction layer on AERO rows (gated, no lexicon), 21/12/2026

**Context.** Operator directive 21/12/2026: drop the lexicon/TERMS direction
entirely, improve the algorithm instead. The bounded_compare evidence leg on
3.jpg showed no raw engine reads hatch-background 11 px words correctly
(paddle `LUCK NMITA` 0.55, vietocr `LOCK NGIPA` 0.43; digits agree across all
engines). The repo's existing correction machinery — `core/ai/ocr_diacritic.py`
(diacritic pass + missing-char fill pass, skeleton/digit veto gates, Ollama
VLM) — is algorithmic, not a dictionary, and is already shipped in the app
behind `SILVER_OCR_LLM_DIACRITIC=1` for legacy rows.

**Change.** `core/aero/compat.py` gains `_llm_fixer()` (process-cached
`DiacriticFixer`, same env gate as legacy `image_reader`: `SILVER_OCR_LLM_DIACRITIC=1`,
`_MODEL` default qwen3.5:4b, `_AUDIT`, `_LIMIT`) and `_apply_llm_fix(rows, path)`
(wraps `fix_image`; never raises — any failure returns original rows). Call
sites: `LegacyCompatAdapter.image()` (source path) and `_pdf()` (captured
render path; PDF rows carry `pdf_pixels_216dpi` so `fix_image` runs the
diacritic pass only — crop-based fill requires `image_pixels` boxes). No
lexicon, no TERMS insertion on the AERO side; the gates in
`ocr_diacritic` remain the only authority on what may be patched.

**Probe (real Ollama qwen3.5:4b, 26 rows from `cad3_c41.json`).** An
environment blocker appeared mid-day — `torch` had been removed from the
Python 3.12 install (paddleocr DET preloads torch → `init_failed:
paddle_import_failed` → 0 rows via both `run_ocr` and the CLI) and
`scikit-image` was absent (controller text-presence hints `unavailable`;
6 suite failures). Operator chose to reinstall: `torch 2.16.0+cpu` +
`scikit-image 0.26.0` restored; suite back to **861/861 OK**. The probe fed
the published controller rows through `_apply_llm_fix` directly: 0/26
contents changed; 4 rows flagged `llm_mark_conflict` + `needs_review`
(`BỘ LÒ M CUON`, `LUCH NEIDAL`, `BAY ERO`, `PPHÒNG NGŨ`). Audit
(`data/verify/c42_audit.jsonl`, 36 entries) shows VLM crop reads are mixed —
`DÂY KÉO` read correctly twice, but `BỌ LÒ XO CUỐN`, `KIMONG NEDOM`,
`PHÒNG NGỮ` differ from GT — and every patch was vetoed by the skeleton /
word-count gates because the raw reads were too corrupted for conservative
correction. Artifact: `data/verify/c42_rows_probe.json`.

**App-path run after env fix (routing + C42, `SILVER_OCR_LLM_DIACRITIC=1`,
qwen3.5:4b).** 26 rows, 0 fallbacks. Correction applied real changes:
diacritic pass `BO LÒ XO CUN → BO LÒ XO CUỐN` (×2, legal diacritic-only
edit); fill pass `LIAK NE → LIAK NENJA`, `KENG NEM → KENG NEDOM` (both also
carrying VLM disagreements → `llm_mark_conflict` + `needs_review`, published
unforced). 4 rows flagged for review, none forced. Digits 6/6 intact
(`1120, 965, 875, 950, 485, 405`) — C41 digit-safety holds through the app
path. Audit: `data/verify/c42_app_audit.jsonl`.

**Conclusion.** The seam works end to end (gate on/off, conflict marking,
audit, fail-open) both through the artifact probe and the live app path. On
3.jpg the correction layer yields small real gains (`CUỐN` diacritics, fill
with review flags) but the hatch-background 11 px words stay far from GT —
consistent with the empirical wall: they need better input pixels
(super-resolution or texture suppression), not looser gates. Loosening the
veto gates to accept the mixed VLM reads would publish wrong text; A3
forbids that. Next candidate improvements, in order of evidence strength:
(1) hatch-aware preprocessing experiment for 11 px words; (2) ranking
tie-break by diacritic richness inside agreement groups (title region:
vietocr member 1 edit from GT vs tesseract member 2 edits) — small,
testable, needs operator sign-off. Runtime environment (torch CPU +
scikit-image) restored 21/12/2026; suite 861/861.

**Tests.** `tests/test_aero_integration.py::LLMFixGateTests` (5 tests):
gate closed by default, stub fixer applies + `llm_before` kept, fixer
exception keeps original rows (identity), empty rows short-circuit, image
seam applies fix when gate open.

## C43 — Bicubic upscale evidence (crops AND full image), rejected, 21/12/2026

**Context.** Operator asked whether raising DPI helps the 11 px hatch words
on 3.jpg (728×718 px @ 96 DPI). Two interpolation legs compared against the
C41 baseline (routing on, no LLM).

**Leg 1 — bicubic on crops at the rec rung (C40, `INTER_CUBIC` 4×,
rec_stage.py ladder).** Sharp digits broke (`1120→1126`, `405→465`); hatch
words unchanged (garbage). Already recorded in C40; default OFF.

**Leg 2 — bicubic on the full image before DET (`cv2.resize` 4×
`INTER_CUBIC`, JPEG q97, then `run_ocr`).** Strictly worse than baseline:
rows 26 → 96 with heavy duplication (`965`×4, `875`×4, `1000`×2 — the last
two are hallucinated digits absent from GT; plus `3`, `—` junk rows). The
title lost all diacritics and truncated (`LƯỚI CHỐNG MUỐI TỰ CUỐN` →
`LUI CHÓNG MUI T`); hatch words stayed garbage (`KHUAG NEbMK`, `LIAON
MERÇA`). GT digits 6/6 survived but intermixed with fabricated numbers.
Mechanism: larger DET scale + tile overlap → duplicate detections;
interpolation softening → paddle drops diacritics; amplified noise →
false-positive rows. Artifact: `data/verify/c42_bicubic4x_rows.json`.

**Conclusion.** DPI is metadata (no effect); pixel interpolation — at crop or
full-image level — does not recover unresolved strokes and actively harms
digits, diacritics, and precision. The resolution wall on hatch background
stands: the remaining candidate is hatch-aware texture suppression (C42
follow-up 1), not upscaling.

## C44 — AERO V3: Final Decision Engine + Character Alignment + Cross-region support, implemented 21/12/2026 (chờ operator review)

**Context.** Người dùng đưa "MASTER PROMPT — AERO V3: Adaptive Evidence-based
Recognition OCR", ưu tiên: (1) Final Decision Engine, (2) Character
Alignment, (3) Cross-region Validation, (4) Confidence Calibration. Audit
cho thấy khoảng trống: `core/aero/` có imaging/regions/recognizers/quality
nhưng KHÔNG có package decision; `aero_final.jsonl` xuất MỌI row kể cả
`review_required`/conflict; không có `aero_unresolved.jsonl`; không có
cross-region validation; confidence chưa hiệu chuẩn (A3).

**Implemented.**

1. Package mới `core/aero/decision/` (8 module): `alignment.py` — DP
   unit-cost align ký tự/từ, lớp dễ nhầm đúng danh sách §8.1
   {0,O,D},{1,I,l},{2,Z},{5,S},{6,8},{8,9},{8,B} CHỈ làm tín hiệu bằng chứng
   (không bảng sửa ký tự); `char_diff`/`word_diff` phân loại
   identical | diacritics_only | confusable_chars | structural.
   `scoring.py` — weights visual .25 / engine_agreement .25 / stability .15 /
   char_alignment .10 / geometry .10 / calibrated .10 / context .05;
   calibrated LUÔN `None` (A3 — chưa có GT) → loại khỏi mẫu số, không bịa số.
   `numeric.py`/`text.py`/`technical.py` — 3 arbiter theo classification;
   `technical.py` dùng `verify_gates.protected_spans` (token bảo vệ: dimension
   /identifier/formula/symbol). `crossregion.py` — support theo overlap +
   height-ratio (≥0.7 / ≥0.85), CHỈ là note bằng chứng, không bao giờ chép
   text giữa region. `engine.py` — `decide_regions`: group  ứng viên
   TEXT GIỐNG NHAU (literal) trong region, representative theo
   (support, engines, index); state = verified | accepted | conflict |
   unresolved; classification = numeric | vietnamese_text | english_text |
   technical_code | mixed.
2. Luật phân xử (không từ điển, không fabricate, không majority-vote):
   khác biệt STRUCTURAL (khác từ/co từ/dấu hiệu số/protected token) ⇒ CHỈ
   verified re-read (Phase 08) giải được, nếu không → conflict
   (`text_word_conflict`/`numeric_structure_conflict`/
   `protected_token_conflict`); khác dấu/confusable ⇒ cần ≥
   `min_distinct_engines` (default 2) engine ĐỘC LẬP cùng đọc MỘT phía
   (technical còn cần stability ≥2 variant); nhiều phía đủ điều kiện ⇒ chấm
   `final_score`, hòa điểm_exact ⇒ conflict `decision_score_tie`; nhiều group
   verified ⇒ conflict `multiple_verified_conflict` (không chọn theo score).
3. Controller: state machine thêm **DECIDED** sau RECOVERING
   (RECOVERING→DECIDED→LAYOUTED); `ControllerOptions.run_decision` default
   True; decision lỗi/skip ⇒ rows giữ nguyên consensus Phase 07/08 (decision
   không bao giờ xóa row); conflict/unresolved ⇒ row `review_required` +
   flags `decision_conflict`/`decision_unresolved` +
   `provenance.aero.decision` (danh sách ứng viên đầy đủ); text được chọn
   thay consensus ⇒ consensus cũ vào `alternatives` (gate `decision_engine`,
   D13 evidence-preserved).
4. Output chain: `compat.RowMapper` chuyển decision/unresolved vào
   `provenance.aero`; `ocr_review.export_aero_content` LOẠI row có state ∈
   `_AERO_UNRESOLVED_STATES = (review_required, conflict, unresolved)` khỏi
   `aero_final.jsonl` (§14.3: final chỉ chứa reading được chọn, không xung
   đột); hàm mới `export_aero_unresolved` ghi `aero_unresolved.jsonl`
   {document_id, version_id, file_path, page_number, bbox, candidates,
   reason, classification} — KHÔNG mất dữ liệu; wire vào `pipeline.py` cạnh
   export `silver_base.jsonl`.
5. `calibrated_confidence` giữ `null` mọi nơi (A3): weight term bị loại và
   normalize lại; không gán confidence giả.

**Evidence.** Suite **905/905 OK** (21/12/2026): 39 test mới
`tests/test_aero_decision.py` (alignment, classification, scoring, 3 arbiter,
crossregion, decide_regions deterministic + text bất biến, integration
controller, RowMapper) + test transition/export cập nhật; 686 test aero
gồm integration paddle/tesseract thật. E2E ảnh thật qua
`LegacyCompatAdapter.image` (21/12/2026): (a) `P051.../01.Cad/1.jpg` —
14 region: 2 accepted (numeric `1870`), 10 conflict, 2 unresolved;
`THANH KÉO` (paddle) vs `THANH KẾO` (vietocr, mỗi phía 1 engine) ⇒
`text_insufficient_engine_agreement` (đúng spec: cần ≥2 engine MỘT phía);
(b) `P081.../ban do hien trang.jpg` — 48 rows: 3 verified, 22 unresolved
(18 word conflict, 2 `protected_token_conflict` `=0.94` vs `-0.94`);
(c) `P088.../WP_20140809_022.jpg` — 4/4 conflict. Chạy `run_ocr` trực tiếp
(single-engine paddle): mọi single reading ⇒ accepted, không row nào mất.
Ảnh benchmark người dùng nêu (`20141020_133445_HDR.jpg`, `Phoi
canh KSVTau.jpg`) không có trong corpus local — dùng ảnh sanity-20 thay thế.

**Behavior change (operator cần biết).** `aero_final.jsonl` SE SHRINK trên
ảnh khó: row trước đây vẫn bị export cưỡng bức giờ nằm ở
`aero_unresolved.jsonl` (thiết kế trung thực — không đoán). Rollback: tắt
`ControllerOptions.run_decision` (hoặc AERO mặc định OFF theo C4) ⇒ hành vi
cũ; riêng việc loại khỏi aero_final là cố định trong `ocr_review` (không có
flag).

**Open.** (1) Calibration chặn bởi GT (A3); (2) cross-region mới ở mức
support-note (chưa có image-evidence/SSIM); (3) `min_distinct_engines=2`
rất bảo thủ với run single-pass — có thể A/B trên corpus GT (rules 4.1,
C11) khi operator duyệt; (4) chờ operator review + chạy benchmark thật.

## C45 — AERO V3.1: group-trước-phân-xử + decision là thẩm quyền cuối (R1-R7), 21/12/2026 (implemented, chờ operator review)

Master prompt V3.1 (operator 21/12/2026) — 7 yêu cầu: (R1) gom vùng chữ thực
tế trước phân xử; (R2) decision engine là thẩm quyền cuối, trạng thái cũ không
ghi đè; (R3) xung đột ⇒ re-read + disputed characters; (R4) bằng chứng ≠ số
lượng ứng viên/variant; (R5) không mất dữ liệu — recovery qua decision;
(R6) đồng bộ output (confidence trong unresolved); (R7) test ảnh thật
before/after. Quyết định:

1. **R1 grouping** (`core/aero/decision/grouping.py` mới): union-Find trên
   cặp region có `overlap = inter/min(area) ≥ 0.6` VÀ cùng text (fold-equal
   hoặc `skeleton_distance ≤ 2`); primary = region key nhỏ nhất
   (deterministic). Chữ giống NHAU ở vị trí khác (không chồng lấn) ⇒ không
   gộp; chồng lấn nhưng text không liên quan ⇒ không gộp +
   `overlapping_different_text` note (review). Cluster ⇒ MỘT
   `decide_regions` pass, ứng viên mọi member gộp vào một decision; row member
   không phát hành — event `region_cluster_merged` +
   `provenance.cluster_members` (kèm bbox) trên row primary. Dedup mức row
   (`regions/dedup.py`, overlap ≥ 0.72) giữ nguyên làm safety net.
2. **R2 row state theo decision**: build_rows map verified→`verified`,
   accepted→`observed`, conflict/unresolved→`review_required`; bỏ nhánh
   verification-override cũ cho row có decision (trước đây decision accepted
   nhưng Phase 08 unresolved giữ row `review_required` và không reason —
   mâu thuẫn trạng thái, nay nhất quán). Garbage final pass (D13) giữ nguyên
   làm safety net. `run_decision=False` ⇒ hành vi V3.0 nguyên văn (rollback).
3. **R3 disputed + reread tracking**: conflict/unresolved mang `disputed`
   (text đối thủ, `char_positions` từ char_diff so với representative,
   word/char kind, structural) — dữ liệu cho re-read cấp vùng + ký tự tranh
   chấp; unresolved record + event `conflict_without_reread` khi không có
   bằng chứng `EVIDENCE_REREAD` cho ứng viên nào. Re-read mức crop ký tự
   riêng: CHƯA làm (cần seam buffer word-level) — limitation đã ghi.
4. **R4 evidence-based confidence**: single group chỉ accepted khi
   `len(engines) ≥ min_distinct_engines` (đồng thuận engine độc lập) hoặc
   verified re-read; một lượt đọc đơn lẻ ⇒ `unresolved
   insufficient_evidence_single_candidate` (+event); group có ứng viên
   Phase-08 unresolved ⇒ `single_reading_phase08_unresolved`. Term scoring
   `preprocessing_stability` LUÔN loại (variant của cùng ảnh không phải bằng
   chứng độc lập — trọng số normalize lại, không bịa).
5. **R5 recovery qua decision**: `decide_regions(recovery=...)` — ứng viên
   Phase 09 (verified/inferred) vào làm ứng viên thường nhưng `source
   recovery` KHÔNG tính vào engine độc lập; region không recognized ⇒
   decision tổng hợp `recovery:<rec_id>` (vẫn có trong decisions/unresolved).
   `rec_stage`: trước đây routed dưới `output_minimum` bị VURT trước phân
   xử — nay GIỮ làm candidate (cờ `below_output_minimum_kept`, first-pass
   vẫn consensus, warning event `language_routing_below_output_minimum`);
   digit-mismatch vẫn loại routed (C41 bảo vệ). Row recovery chỉ final khi
   decision chọn (`decision_selected`), ngược lại `review_required` +
   `decision_not_selected`/`decision_conflict`/`decision_unresolved` +
   `provenance.decision` (không mất).
6. **R6 output sync**: `export_aero_unresolved` — candidates giờ là object
   `{text, confidence, engine}` (trước chỉ string), thêm `aero_state`,
   `disputed`, `reread_attempted`; reading suspect bị `export_aero_content`
   loại mà không ở trạng thái unresolved TRƯỚC ĐÂY BIẾN MẤT — nay ghi với
   reason `suspect_reading_not_final`.
7. **R7 before/after ảnh thật** (4 ảnh: cad 1/2/3.jpg +
   20141020_133445_HDR.jpg; harness + artifacts `data/verify/aero_v3r7/`):
   cad1 7 rows/0 final (không đổi), cad2 6/2 (không đổi), cad3 26/3 (không
   đổi); HDR rows 373→349 (24 duplicate bị cluster gộp), final 37→46
   (verified 36→45), unresolved 336→303, dup pairs 84→59, 209→196s.
   **0 cặp dup trong row FINAL** ở cả hai leg; text lặp trong final
   (`5400`×4, `220`×4, `100`×3...) đều khác vị trí (overlap 0.0 — hợp lệ,
   không gộp). Suite **923/923 OK** (test grouping/disputed/reread/recovery/
   export mới + cập nhật hợp đồng single-candidate).

**Honesty (R7).** GT chỉ tồn tại cho `1.jpg` (8 nhãn, memory
`aero-first-visual-gt-comparison`); `2.jpg`/`3.jpg`/HDR không có GT local ⇒
chỉ đo được cấu trúc (rows/final/dups/time), không đo correct/wrong. CAD
không đổi kết quả vì xung đột text từ V3.0 vẫn còn nguyên (đúng thiết kế:
không đoán).

**Behavior change (operator cần biết).** Ảnh CAD/scan mà mỗi vùng chỉ có một
lượt đọc đơn lẻ giờ cho `aero_final.jsonl` RỖNG (mọi thứ sang unresolved)
cho đến khi ≥2 engine đồng thuận hoặc re-read verified — chủ ý theo R4
("confidence cao ≠ đúng"). Rollback: `ControllerOptions.run_decision=False`
(hành vi V3.0) hoặc tắt AERO (C4).

## C46 — AERO V4: Search-Oriented OCR (4 trạng thái + aero_search.jsonl), 21/12/2026 (implemented)

Master prompt V4 (operator 21/12/2026): tổ chức lại quanh mục đích TÌM
KIẾM — không ép mọi vùng vào nhị phân final/unresolved; mã có chữ cái được
giữ; vùng chỉ số bỏ qua; confidence không phải thẩm quyền duy nhất; không
đoán bằng từ điển/LLM; benchmark ảnh thật có keyword recall; báo cáo trung
thực. Quyết định:

1. **4 trạng thái decision** (`core/aero/decision/engine.py`):
   - `verified`: re-read verified HOẶC ≥ `min_distinct_engines` engine độc
     lập đồng thuận từng chữ HOẶC đồng thuận vị trí word (`search_label_
     consensus` — chọn literal quan sát sạch nhất, KHÔNG ghép chuỗi mới);
   - `searchable`: MỘT fold class duy nhất qua cổng chất lượng `_quality_ok`
     (≥2 chữ cái, noise không chiếm ưu thế, calibrated conf ≥ 0.5) — phủ
     đồng thuận đã normalize dấu/prefix và lượt đọc đơn lẻ chất lượng cao;
   - `unresolved`: nhiều fold class không đồng thuận
     (`search_multi_reading_conflict`), chất lượng không đủ, hoặc nhiều ứng
     viên verified xung đột;
   - `deferred`: không có chữ cái (gồm số thuần `1880`, `6300`) — giữ tọa độ
     + kết quả thô trong `silver_base.jsonl`, loại khỏi mặt trận search.
   Mã có chữ cái (`HD100`, `Đ12`, `A-001`) đối chiếu đầy đủ, KHÔNG fuzzy
   (cấm `HD100`↔`HD101`).
2. **Confidence không phải thẩm quyền duy nhất**: `calibrated_confidence`
   theo engine (`ENGINE_CONF_BASE`: vietocr .80, tesseract .75, paddle .85);
   trạng thái quyết bởi cấu trúc đồng thuận + cổng chất lượng, conf chỉ là
   một input của `_quality_ok`. `fold_for_match` CHỈ dùng để so sánh — text
   phát hành luôn là literal quan sát được.
3. **Recognition** (`core/aero/compat.py`): VietOCR primary, Tesseract
   fallback, Paddle Recognition opt-in `SILVER_AERO_PADDLE_REC=1` (detection
   luôn Paddle); bundled→tesseract. Rollback decision:
   `SILVER_AERO_SEARCH_TEXT_ONLY=0` ⇒ hành vi V3.1; `is_aero_final` không
   đổi ⇒ `searchable` tự động không vào silver/handoff.
4. **Output** (`core/processing/ocr_review.py`): `aero_search.jsonl` mới
   (verified+searchable, `{document_id, region_id, content, state,
   page_number, bbox}`); unresolved bỏ qua deferred+searchable;
   `aero_final.jsonl` giữ hợp đồng cũ (chỉ verified+accepted).
5. **Search index** (`pipeline/silver_transfer/search_silver.py`, `cli.py`,
   `core/processing/pipeline.py`): `--aero-search` nạp `aero_search.jsonl`
   (bảng chunks + cột `state`); search keyword: penalty trạng thái
   `ORDER BY score + CASE state verified 0 ELSE 0.5`; fuzzy (difflib ≥ 0.85,
   n=3) CHỈ cho token chữ ≥5 ký tự không số — mã exact-match.
6. **Benchmark before/after** (harness `.opencode/tmp/aero_v4_bench.py`,
   artifact `data/verify/aero_v4/bench_v4.json`; v4 = `SEARCH_TEXT_ONLY=1` +
   `PADDLE_REC=0` (2 engine); legacy = `SEARCH_TEXT_ONLY=0` + `PADDLE_REC=1`
   (3 engine) — cùng codebase, cách ly tầng decision/search + cấu hình
   engine):

   | ảnh | rows | final v4/legacy | search v4/legacy | unresolved v4/legacy | giây v4/legacy |
   |---|---|---|---|---|---|
   | cad 1.jpg | 7 | 1/2 | 5/0 | 1/5 | 14.4*/5.2 |
   | cad 2.jpg | 6 | 1/2 | 2/0 | 2/4 | 4.9/4.5 |
   | cad 3.jpg | 26 | 0/2 | 11/0 | 9/24 | 11.0/11.8 — recall **4/7 vs 0/7** |
   | HDR | 563/566 | 12/19 | 38/0 | 333/547 (192 deferred) | **91.8/130.4** |
   | LCM 1.pdf | 107 | 10/10 | 23/0 | 78/97 | 36.0/40.2 |

   *cad1 v4 gồm warmup lượt đầu (nạp weights VietOCR). Suite **947/947 OK**
   (13 test mới `tests/test_aero_v4_search.py` + cập nhật integration/
   routing).

**Honesty.** (a) GT chỉ có cho `1.jpg`; recall chỉ đo được trên 7 nhãn
keyword của `3.jpg` (danh sách operator): V4 4/7 vs legacy 0/7. (b) 3 keyword
miss (`khung nhôm`, `dây kéo`, `phòng ngủ`) là lỗi NHẬN DẠNG, không phải
tầng decision: chữ CAD xoay bị đọc garbled (`KHUNG NHÔNG`, `PPHÒNG NGŨ` giữ
`search_multi_reading_conflict`; `KHUNGNEDED`, `KHUNGHEOM` phát hành
searchable nhưng không khớp query sạch), `dây kéo` không được detect.
(c) HDR: final V4 GIẢM 19→12 (luật verified chặt hơn) nhưng mặt trận search
bù bằng 38 searchable; 192 vùng chỉ-số chuyển deferred theo spec. (d)
"legacy" ở đây là hành vi V3.1 trên codebase hiện tại (không phải V3.1 gốc
paddle-primary). (e) rows HDR 563/566 lệch vì cấu hình engine khác nhau ⇒
detection khác nhau.

**Behavior change (operator cần biết).** Mặc định
`SILVER_AERO_SEARCH_TEXT_ONLY=1`: app xuất thêm `aero_search.jsonl` và index
nạp bằng `--aero-search`; row `searchable` không vào final/filled/handoff.
Rollback: `SILVER_AERO_SEARCH_TEXT_ONLY=0` (hành vi V3.1) hoặc tắt AERO (C4);
Paddle Recognition: `SILVER_AERO_PADDLE_REC=1`.

## C47 — Gỡ PaddleOCR khỏi app path; detection chuyển sang VLM grounding (qwen3.5), 21/12/2026 (implemented)

Chỉ thị operator (21/12/2026): "bỏ paddle OCR ra hoàn toàn khỏi app đi" +
"hãy tìm tool khác để khoanh vùng chữ thay thế đi". Quyết định + bằng chứng:

1. **Thay detector = VLM grounding Ollama local**
   (`core/aero/regions/det_vlm_ground.py`, adapter mới `vlm_ground_det`;
   `detect_stage.DEFAULT_ADAPTER`): mỗi tile gửi qwen3.5:4b (env
   `SILVER_AERO_VLM_MODEL`), trả JSON `{lines:[{text, box 0-1000}]}` với
   `format=schema`, `think: False` (BẮT BUỘC — thinking model thiếu cờ này
   content trả rỗng), temp 0, num_predict 6000, cap cạnh dài 2048. Adapter
   CHỈ lấy **box** (detection thuần) — text grounding bị bỏ, recognizer đọc
   lại crop. Không có score ⇒ `score_available=False`, scores toàn None,
   `raw_access="vlm-grounded"`.
2. **Probe bằng chứng** (`.opencode/tmp/vlm_grounding_probe.py`, 21/12/2026):
   - baogia: 4b+9b đều trả 41 box;
   - 1.jpg: 4b localize 6/8 nhãn GT kể cả `THANH NHÔM ĐỨNG` dọc + `THANH
     KÉO` đúng dấu — vùng paddle det miss / OCR đọc sai;
   - 3.jpg: thấy `DÂY KÉO` (OCR miss hẳn) + số dọc `1000`;
   - box lệch hệ thống ≤ ~6% chiều cao ảnh (overlay kiểm tra) ⇒ pad dư
     (`pad_x=max(4, 0.3·bw)`, `pad_y=max(6, 0.5·bh)`); box suy biến bị bỏ
     kèm warning;
   - Tesseract TSV probe thay detector (`.opencode/tmp/tesseract_det_probe.
     py`): baogia 35 dòng box tốt nhưng **cad1 chỉ 1 dòng** ⇒ loại.
     CRAFT/DBNet-ONNX = lựa chọn nâng cấp (cần download weight một lần).
3. **Phạm vi gỡ paddle (chỉ app path)**:
   - `ocr_router.open_ocr`: mode `("tesseract", "google")`, mặc định
     tesseract; nhánh PaddleReader gỡ (google giữ);
   - `pipeline.py`: subprocess chỉ `--ocr tesseract`; in-process
     `open_ocr("tesseract")`;
   - `compat.py`: env `SILVER_AERO_PADDLE_REC` + nhánh paddle fallback gỡ;
   - module paddle (`det_paddle_ppocr.py`, `rec_paddle.py`,
     `core/ocr/paddle_engine.py`) + nhánh registry **giữ cho dev tools**
     (không thuộc app); tools còn tham chiếu paddle (`tools/bench_ocr.py`,
     `aero_bench.py`, `aero_detect/recover/recognize/controller
     --primary paddle_rec`) sẽ lỗi nếu dùng — dọn sau khi operator duyệt.
4. **Honesty candidate**: `build_candidate` trước đây hardcode
   `raw_access="engine-filtered"`; nay lấy theo identity detector
   (`detector_dict.get("raw_access") or engine-filtered`) — candidate báo
   đúng `vlm-grounded`.
5. **Suite 955/955 OK**: 8 test mới `tests/test_aero_vlm_det.py` (fake
   Ollama, không gọi server thật); 3 test mode paddle trong
   `test_ocr_no_marks` viết lại theo tesseract (ensemble/regions paddle-only
   chết, hybrid tesseract+vietocr sống); `test_aero_preflight` truyền
   tường minh `PaddlePPDetAdapter`; integration test không còn kỳ vọng
   paddle_rec fallback.

**Smoke e2e** (`.opencode/tmp/aero_det_smoke.py`, Ollama live): baogia
`success` 64 candidate/93.5s (khớp 64 rows bench V4), 1.jpg `success`
12 candidate/8.7s, 0 rejected, `raw_access=vlm-grounded`.

**Honesty.** (a) Detection chậm hơn paddle det (mỗi tile một call Ollama;
cache InferenceCache giảm chi phí chạy lại). (b) Legacy app path (non-AERO)
giờ Tesseract-only — chất lượng tiếng Việt không paddle CHƯA benchmark.
(c) Box grounding lệch hệ thống có thể kéo theo dòng kế bên khi pad —
decision layer + recognizer xử lý. (d) `SILVER_AERO_PADDLE_REC` gỡ ⇒ không
còn rollback về hành vi paddle từ app (chỉ qua dev tools / git).

**Behavior change (operator cần biết).** AERO detection cần Ollama local +
model vision; thiếu model ⇒ `DetectorInitError` tường minh, KHÔNG fallback
im lặng sang engine khác.
