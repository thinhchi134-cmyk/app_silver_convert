# AERO OCR V2 — Master Technical Specification

**AERO**: Adaptive Evidence-driven Recognition and OCR.

Trạng thái: **ĐỀ XUẤT — CHƯAimplement; chờ phê duyệt con người.**
Phạm vi tài liệu này: kiến trúc + thiết kế kỹ thuật cho Phase 00–11. Không có
code V2, dependency, model hay thay đổi source nào được tạo bởi tài liệu này.

Quy ước bằng chứng:

- **[verified]** — đọc trực tiếp từ source/repo tại branch `feature/ocr-v2`
  (HEAD `1aab7e4`) hoặc thực thi trong repo; citation `file:line`.
- **[proposed]** — thiết kế mới của V2, chưa chạy, chưa validate.
- **[experimental]** — ứng viên model/kỹ thuật cần benchmark + phê duyệt trước
  khi vào đường production.
- Số liệu hiệu năng duy nhất được trích từ `docs/ocr/LEGACY_BASELINE.md` và
  `docs/ocr/BENCH_VERIFICATION_00B2.md` (preliminary, sanity-20, GPU — KHÔNG
  phải target production). Không có con số accuracy nào tồn tại (chưa có GT).

Tài liệu liên quan: `ARCHITECTURE.md` (sơ đồ, boundaries B1–B9),
`DEVELOPMENT_RULES.md` (rules áp dụng mọi phase), `DECISION_LOG.md`,
`PROGRESS.md`, `LEGACY_OCR_AUDIT.md` (gọi tắt AUDIT), `LEGACY_BASELINE.md`,
`ANNOTATION_FORMAT.md`, `OUTPUT_PROVENANCE.md`.

---

## Phần A — Tổng quan chiến lược

Selective rewrite, không phải thay thế:

1. **Giữ nguyên** hệ chuyển đổi tệp, legacy OCR (`core/ocr/*`), chunking, export, UI.
2. **V2 là subsystem cô lập** trong package mới (đề xuất: `core/aero/`), chỉ
   chạm hệ thống qua các seam công khai đã xác minh (AUDIT §7, ARCHITECTURE B1–B9).
3. **Reuse algorithm đã chứng minh qua adapter tường minh** — phân loại
   KEEP/WRAP/REFACTOR trong AUDIT §5 là nguồn duy nhất cho việc reuse; các gate
   chống hallucination của legacy (ensemble vote, `ocr_diacritic` gates,
   `correction_rules`, hybrid `_supports_change`) là "tài sản trí tuệ" được
   port qua adapter, không copy lan man.
4. **Fallback legacy luôn trực** — mọi lỗi/thiếu model/budget/cờ tắt của V2 đều
   có đường về kết quả legacy.
5. **Evidence trước, text sau** — mọi stage sinh candidates + rationale;
   controller là quyền quyết định cuối cùng; text đã `verified` không bị
   pass độc lập ghi đè (khắc phục D13 AUDIT).

Ba execution level (fast / adaptive / deep recovery) và state machine 10 stage
chi tiết trong `ARCHITECTURE.md` §4–§5.

## Phần B — Internal data contracts (định hình ở Phase 00)

Tất cả type dưới đây là **[proposed]**; Phase 00 hiện thực hóa trong
`core/aero/types.py` + `core/aero/evidence.py`. Nguyên tắc: JSON-serializable,
immutable (dataclass frozen), mỗi object mang `id` + hash tham chiếu trong
EvidenceStore.

### B.1 AeroConfig

```python
AeroConfig = {
  "enabled": False,                    # kill-switch tổng; mặc định FALSE → legacy
  "level_cap": "deep",                 # fast | adaptive | deep (trần escalation)
  "device": "cpu" | "gpu",
  "min_confidence": 0.85,              # mặc định = legacy (pipeline.py:799)
  "tesseract": {"path": None, "languages": "vie+eng"},
  "det": {"primary": "paddle_ppocr", "secondary": None, "residual": False},
  "rec": {"baseline": ["paddle_rec"], "vietocr": False, "trocr": False, "parseq": False},
  "verify": {"llm": False, "llm_model": "qwen3.5:4b", "llm_limit": 0},
  "budgets": {"image_seconds": None, "stage_attempts": {}, "llm_calls": 0,
              "vram_mb": None, "max_scales": 3, "max_variants_per_region": 4},
  "paths": {"evidence_dir": "data/aero/evidence", "cache_dir": "data/aero/cache"},
}
```

Config là object tường minh (khắc phục D8: env-var toàn tiến trình);
`ConfigResolver` map từ CLI/env hiện hữu **một lần** tại seam, round-trip được
qua `checkpoint.json` settings (B7).

### B.2 ImageEvidence

```python
ImageEvidence = {
  "id": str, "sha256": str, "path": str, "kind": "image"|"pdf_page",
  "page": int|None, "bytes": int, "format": str, "size": [w, h],
  "exif": {...}, "opened_via": "pil"|"pyvips",
  "original_untouched": True,          # bất biến: V2 không bao giờ ghi đè file gốc
}
```

### B.3 Candidate ( detector / recognition / region / preprocessing )

```python
Candidate = {
  "id": str, "kind": "det"|"region"|"rec"|"variant",
  "source": {"model": str, "adapter": str, "model_card_version": str,
             "scale": float|None, "tile_ref": str|None, "variant_ref": str|None},
  "geometry": {"bbox": [x1,y1,x2,y2]|None, "polygon": [[x,y],...]|None,
               "coordinate_space": "image_pixels"|"pdf_pixels_216dpi"|"emf_device"},
  "text": str|None,
  "confidence_raw": float|None, "confidence_calibrated": float|None,
  "state": "observed"|"verified"|"corrected"|"inferred"|"unreadable"|"review_required",
  "supersedes": str|None, "rationale": str|None,
}
```

Geometry **luôn** trong hệ tọa độ ảnh gốc (yêu cầu Phase 02); scale/tile là
metadata truy ngược được.

### B.4 EvidencePack

File bất biến (append-only, đóng gói theo hash) cho mỗi lần chạy V2 trên một
item: `{item_key, config_snapshot, image_evidence, candidates[], decisions[],
budget_ledger, final_rows, hashes}`.

> **Amendment 7 (duyệt 18/12/2026):** Lưu trữ bền (persist) **ảnh khách hàng,
> crops và text trích xuất** bị **TẮT mặc định** cho tới khi có privacy &
> retention policy được duyệt (DECISION_LOG A11/O9). Mặc định evidence chỉ gồm
> **metadata** (hash, kích thước, metric, tham chiếu); persist nội dung ảnh/
> crop/text là cờ riêng `persist_content`, mặc định `false`, và khi bật cũng
> chỉ được ghi vào thư mục đã duyệt về privacy. Lưu dưới `data/aero/evidence/` (gitignore;
nội dung có thể chứa text khách hàng — privacy rule DEVELOPMENT_RULES 7.4).

### B.5 ModelCard + ModelAdapter protocol

```python
ModelCard = {"name": str, "version": str, "checkpoints": [...], "languages": [...],
             "charset": str|None, "input_limits": {...}, "device": "cpu"|"gpu"|"any",
             "resource": {"vram_mb_est": float|None, "ram_mb_est": float|None},
             "license": str, "experimental": bool}

class ModelAdapter(Protocol):
    def card(self) -> ModelCard: ...
    def available(self) -> bool: ...          # checkpoint/import/thiết bị
    def run(self, evidence, request) -> list[Candidate]: ...   # CHỈ trả candidates
```

Adapter **không** mutate rows cuối; không đọc config toàn cục; lỗi raise
exception có type rõ (controller map về DEGRADED/fallback).

### B.6 Error/warning contracts

- Lỗi trong `ocr.image` không escape: adapter map về contract B4
  (`([], None, "OCR failed: <Type>", "METADATA_ONLY", False)` / `"PARTIAL"`).
- Mọi degradation của V2 (pass lỗi, budget hết, engine skip) là **event có đếm
  được** trong execution report — không còn `warnings.warn` silents như legacy
  (khắc phục D10 AUDIT).

---

## Phase 00 — Foundation (PREPARATION — HOÀN THÀNH 18/12/2026)

> **Amendment 1 (duyệt 18/12/2026):** Phase 00 là **preparation only** —
> audit (00A), benchmark (00B/00B.2/00B.3), kiến trúc + spec (00C). Không còn
> là phase triển khai; không tạo Phase 00D/00E riêng. Phần dưới giữ nguyên là
> thiết kế gốc; **foundation triển khai tối thiểu được merge vào Phase 01**
> (Amendment 2).

**1. Objective.** Định hình và hiện thực hóa toàn bộ contract nền: integration
boundary, data contract (Phần B), config contract, model adapter interface,
error/warning contract, immutable evidence storage, controller foundation
(state machine + budgets), và cổng benchmark/regression. Chưa có logic nhận
dạng nào.

**2. Input data.** Seam hiện hữu [verified]: `open_ocr` (`ocr_router.py:85`),
`ocr.image/pdf_page/pdf_image_retry`, row schema AUDIT §2.3, 4 seam + status
behavior AUDIT §7; các module reuse theo AUDIT §5; harness `tools/bench_ocr.py`
v00b-3; suite 215 tests.

**3. Output data.** Package `core/aero/` (đề xuất cấu trúc — ARCHITECTURE §3):
`types.py`, `evidence.py` (EvidenceStore append-only + hash pack),
`config.py` (AeroConfig + ConfigResolver + round-trip checkpoint),
`budgets.py` (RetryBudget/TimeBudget/VramBudget + ledger),
`controller.py` (state machine skeleton: mọi transition ghi decision log;
stage chưa implement → pass-through có ghi lý do),
`compat/LegacyCompatAdapter` (mặc định route 100% legacy; khi `enabled` thì
route V2 skeleton cho tới khi stage có thật),
`adapters/base.py` (ModelAdapter protocol + ModelCard validation),
`reuse/` (wrapper ban đầu cho `correction_rules`, `deskew`, `emf_text` — chỉ
interface + contract test, chưa thay đổi hành vi).

**4. Responsibilities.** Contract đúng một lần; isolation boundary được test
hard (lint-style test: `core/aero` không import `app/`, `pipeline/`;
`core/ocr` không import `core/aero`); fallback mặc định an toàn; observability
hook từ ngày đầu.

**5. Algorithms.** Không có algorithm nhận dạng. Chỉ: sha256, JSONL pack,
state machine transitions, budget arithmetic.

**6. Proposed tools and model candidates.** Không có model. Tool: stdlib +
Pillow + pytest-style unittest (repo dùng unittest, pytest không cài — giữ
unittest). Không dependency mới [verified: suite chạy bằng
`.venv-gpu -m unittest discover -s tests`].

**7. Module boundaries.** Như output mục 3. Ràng buộc: `compat/` là module
duy nhất thấy seam; `controller` là module duy nhất được ghi final rows.

**8. Control and routing logic.** Cờ `AERO_ENABLED` (env `SILVER_AERO_ENABLED`,
mặc định false) + `level_cap`. Controller skeleton thực hiện tuần tự
transition rỗng; mọi stage trả "not_implemented" → adapter fallback legacy.

**9. Failure modes.** (a) Contract drift với seam thật → bắt bằng contract
test; (b) evidence pack phình to không kiểm soát → giới hạn kích thước +
compression policy từ Phase 00; (c) vòng lặp state machine → transition table
đóng, test mọi edge.

**10. Fallback behavior.** `enabled=false` hoặc bất kỳ lỗi khởi tạo V2 nào →
gọi `open_ocr` legacy y như hôm nay (code path hiện tại giữ nguyên 100%).

**11. Dependencies on other phases.** Không phụ thuộc phase nào. Là nền của
tất cả phase còn lại.

**12. Unit tests.** Budget exhaustion đúng thứ tự abort; evidence append-only
(sửa pack sau đóng gói → lỗi); state machine: mọi transition hợp lệ/lệch;
config round-trip qua JSON + equality semantics kiểu `checkpoint.json`;
ModelCard validation thiếu trường → reject.

**13. Integration tests.** (a) Seam contract test B1–B9 với fixture: gọi
`open_ocr(...)` qua compat adapter với V2 enabled-but-empty → output **byte-
equal** với legacy trực tiếp trên fixture images; (b) error contract: adapter
gây lỗi tổng → đúng tuple `([], None, "OCR failed: ...", "METADATA_ONLY", False)`;
(c) isolation test: import-graph scan.

**14. Acceptance criteria.** Suite hiện hữu xanh (215 + test mới); contract
test B1–B9 xanh; không file nào ngoài `core/aero/`, `tests/`, `docs/` bị sửa;
`AERO_ENABLED` mặc định false được test; benchmark harness chạy được với config
V2-null (đường chuẩn bị cho Phase 11 A/B).

**15. Explicit out-of-scope.** Model thật; image profiling; bất kỳ stage logic
nào; UI; bundled runtime; sửa legacy; dependency mới.

---

## Phase 01 — Image Intelligence (MANDATORY) + Minimal Foundation (merged)

> **Amendment 2 (duyệt 18/12/2026):** Phase 01 bao gồm **Foundation tối thiểu
> cần cho chính nó** (AeroConfig, ImageInput, ImageEvidence, ImageProfile,
> ProcessingState, structured events, evidence references, controller tối thiểu,
> budget foundation) **cộng toàn bộ Image Intelligence** của spec gốc. Không
> implement global controller đầy đủ (Phase 10), không module placeholder cho
> phase sau, không khởi tạo model OCR.

**1. Objective.** Load + EXIF normalization; quality profile (blur, contrast,
brightness, noise); resolution/aspect analysis; preliminary text-presence
estimation; tín hiệu semantic routing tùy chọn (SigLIP).

**2. Input data.** Đường dẫn file / bitmap trang PDF đã render; ImageEvidence
(Phase 00); hành vi mở ảnh legacy để tương thích: PIL open + EXIF transpose,
DecompressionBomb → pyvips fallback [verified: `ocr_router.py:354`].

**3. Output data.** `ImageProfile`:
```python
{"quality": {"blur_score": float, "contrast": float, "brightness": float,
             "noise_estimate": float, "quality_confidence": float},
 "geometry": {"size": [w,h], "aspect": float, "megapixels": float,
              "orientation": str},
 "text_presence_hint": "likely"|"possible"|"unlikely"|"unknown",
 "routing_hints": {...},          # ví dụ: "drawing-like", "photo-like"
 "profile_version": str}
```
+ bản ghi evidence (metricsRaw, không chỉ kết luận).

**4. Responsibilities.** Chỉ **đo lường và gợi ý**; không reject ảnh, không
quyết định level (controller làm ở Phase 10), không localize chữ.

**5. Algorithms.** [proposed] Blur: variance-of-Laplacian chuẩn hóa theo
resolution (candidate; so sánh tương đối giữa các ảnh cùng corpus, không có
ngưỡng tuyệt đối tự chế). Contrast/brightness: histogram percentiles. Noise:
MAD của residual high-pass (ước lượng, tương đối). Text-presence hint: tổ hợp
proxy giá rẻ (số cạnh/đường thẳng dài, tương phản vùng text-like) — CHỈ là
hint xác suất, không bao giờ là quyết định loại ảnh. Calibration trên phân
phố corpus (bước bắt buộc trước khi gán bucket — không fabricate ngưỡng).

**6. Proposed tools and model candidates.** MANDATORY: Pillow 10.2 + numpy
2.3.5 [verified installed]; cv2 chỉ khi cần (3 phân phối OpenCV cùng tồn tại —
rủi ro import resolution, AUDIT §6; nếu dùng phải ghi vào ModelCard).
EXPERIMENTAL: SigLIP2 (`google/siglip2-base-patch16-224` — prototype search
đã tồn tại ngoài OCR scope, `search_silver.py`; `transformers` CHƯA cài
[verified AUDIT §6]) — cần phê duyệt dependency + quyết định chạy CPU hay
GPU-chia-se-VRAM; thay thế khả dụng: Ollama local vision (qwen3.5:4b có vision
[verified memory/env]) làm router chất lượng thấp hơn nhưng không cần deps mới.

**SigLIP rules (bắt buộc):** chỉ là semantic routing signal; KHÔNG localize;
KHÔNG reject image vì xác suất chữ thấp; chỉ được phép (i) gán routing hint,
(ii) ưu tiên thứ tự xử lý, (iii) cân nhắc level escalation cùng bằng chứng
khác. Adapter đặt cờ `experimental=True` cho tới khi có benchmark trong repo.

**7. Module boundaries.** `stages/profile.py` + `adapters/semantic/`
(siglip experimental, default off). Không stage nào khác đọc file ảnh trực tiếp
ngoài qua EvidenceStore.

**8. Control and routing logic.** Profile là input cho: level selection (Phase
10), scale plan (Phase 02), rec routing (Phase 07), verify (Phase 08). Stage
01 không tự escalate.

**9. Failure modes.** File hỏng/đặc biệt: CMYK, palette, multi-frame TIFF,
panorama cực đoan, decompression bomb, EXIF sai orientation. Probe lỗi →
profile trường "unknown" thay vì exception.

**10. Fallback behavior.** Lỗi mở ảnh hoàn toàn → đi theo contract error legacy
(B4: `"OCR failed: <Type>"`, METADATA_ONLY). Probe chất lượng lỗi → profile
trung tính, level mặc định adaptive.

**11. Dependencies on other phases.** Phase 00. Cung cấp cho 02, 03, 07, 08, 10.

**12. Unit tests.** Ảnh tổng hợp: sắc/nhòe, sáng/tối, nhiễu cao/thấp → thứ tự
metric đúng (không cần ngưỡng tuyệt đối); EXIF 6 rotation → size sau transpose
đúng; bomb/TIFF đa khung không crash; SigLIP off mặc định; hint "unlikely"
không bao giờ dẫn tới reject (test bất biến).

**13. Integration tests.** Chạy profile trên sanity-20 (20 ảnh) + thu phân
phố metric làm dữ liệu calibration (không cần GT); so thứ hạng metric với
đánh giá mắt mẫu nhỏ bởi người (ghi vào PROGRESS, không tự kết luận).

**14. Acceptance criteria.** 100% mục không crash trên corpus thử; phân bố
metric được ghi lại để calibration; mọi ngưỡng/đurface bucket còntrạng thái
"pending calibration" trong DECISION_LOG (chưa gán số bịa); SigLIP adapter
chỉ tồn tại sau approval và mặc định tắt.

**15. Explicit out-of-scope.** Localize chữ bằng SigLIP; reject ảnh; super-
resolution; bất kỳ model nào chưa approval; quyết định level (Phase 10).

---

## Phase 02 — Adaptive Resolution (MANDATORY)

**1. Objective.** Resize bảo toàn aspect; multi-scale; tiling overlap; giữ
toàn cảnh ảnh; xử lý biên tile; coordinate transformation + recovery về hệ
tọa độ ảnh gốc; processing budgets. Mọi detection polygon phải traceable về
ảnh gốc.

**2. Input data.** ImageProfile (Phase 01), ảnh gốc qua EvidenceStore,
AeroConfig.budgets.

**3. Output data.** `ScalePlan`:
```python
{"scales": [{"scale": float, "tiles": [{"tile_ref", "box", "overlap_ref"}]}],
 "context_pass": {"scale": float, "enabled": bool},
 "budgets": {"max_tiles": int, "est_seconds": float},
 "coordinate_mapper": "CoordinateMapper@version"}
```
và `CoordinateMapper` (forward: original→processing space; inverse:
processing→original; một quy ước làm tròn DUY NHẤT).

**4. Responsibilities.** Hình học thuần; không detect, không recognize.
Khắc phục trực tiếp D9 AUDIT: bbox dùng `int()` còn polygon dùng `round()`
(`ocr_router.py:222-223,233`) → V2 dùng một mapper, round-trip test được.

**5. Algorithms.** [proposed] Baseline tham chiếu: geometry tiling legacy
(TILE=2400/STRIDE=2160, `ocr_router.py:19-21`) [verified] làm điểm neo
tương thích. Scale pyramid chọn theo megapixels + blur profile (raster nhỏ
→ upscale trước detect; ảnh cực lớn → scale cao trước, zoom vùng nghi chữ).
Overlap đủ để một text-line không bị cắt dọc biên (overlap ≥ ước lượng chiều
cao line × hệ số — hệ số từ calibration, không bịa). Seam handling: vùng
overlap là "merge zone" cho Phase 04. Full-image context: pass low-res toàn
ảnh cho layout hints (Phase 10) và residual search (Phase 03).

**6. Proposed tools and model candidates.** Không model mới. Pillow/numpy;
pyvips cho bomb [verified installed 3.2.0].

**7. Module boundaries.** `stages/resolution.py` + `geometry.py`
(CoordinateMapper — dùng chung bởi mọi stage).

**8. Control and routing logic.** ScalePlan bị giới hạn bởi
`budgets.max_scales`/`max_tiles`; plan vượt budget → giảm scale cao nhất, ghi
ledger. Ảnh nhỏ (< ngưỡng corpus) → single-scale, không tile.

**9. Failure modes.** Panorama aspect cực đoan (tile dọc/nằm); ảnh >50MP
(memory); sai phép → polygon drift ±px claim coordinate_space sai (D9); tile
cắt chữ ở biên.

**10. Fallback behavior.** Mapper/plan lỗi → quay về geometry chunks legacy
(TILE/STRIDE) với flag `legacy_geometry=True` ghi vào evidence.

**11. Dependencies on other phases.** Phase 00, 01. Cho Phase 03 (tiles),
04 (merge zone), 05 (baseline), 10 (context pass).

**12. Unit tests.** Round-trip transform trên lưới tổng hợp: bbox và polygon
sai số ≤ 0.5px sau inverse; mọi pixel ảnh gốc thuộc ≥1 tile (coverage
property); overlap ≥ yêu cầu line-height; aspect bảo toàn (|w/h trước−sau|
≤ ε); max_tiles được tôn trọng; legacy-geometry fallback path test được.

**13. Integration tests.** brotex.jpg (10503×5904, empty-output item của
sanity-20) + dsc_1641/1662 (3104×1746): ScalePlan hợp lý, không OOM, thời gian
lập plan < 1% latency detect.

**14. Acceptance criteria.** Bất biến "mọi polygon V2 traceable về ảnh gốc"
pass property test; budget ledger ghi cho mỗi plan; không có hệ tọa độ thứ hai
nào tồn tại ngoài CoordinateMapper.

**15. Explicit out-of-scope.** Super-resolution/tile upscaling tạo pixels mới
(Phase 06 quyết định biến thể); detect/recognize; PDF render scaling
(pdf_reader giữ quyền render — B3).

---

## Phase 03 — Multi-Model Text Detection (adapters độc lập)

**1. Objective.** Detector adapter độc lập: PP-OCR detector làm **primary**
(mandatory), CRAFT làm **secondary** (experimental), DBNet++ làm benchmark
alternative (experimental). Hỗ trợ primary detection, targeted secondary
detection, residual text search. KHÔNG yêu cầu mọi detector chạy mọi ảnh.

**2. Input data.** ScalePlan + tiles (Phase 02), ImageProfile (Phase 01 —
gợi ý vùng cần secondary/residual), engine pool + budget (Phase 00).

**3. Output data.** `list[DetectorCandidate]` (kind="det", B.3) — **chưa qua
bộ lọc confidence của engine**, có model card, scale, tile_ref, geometry trong
hệ ảnh gốc qua CoordinateMapper.

**4. Responsibilities.** Chỉ chạy adapter + chuẩn hóa output detector về
Candidate. Không gộp, không lọc, không quyết định (Phase 04 làm).

**5. Algorithms.** [proposed] Trích detection map/box từ từng engine theo API
công khai của adapter; chuẩn hóa về polygon + score; map về ảnh gốc. Ghi rõ
giới hạn: nếu engine chỉ trả box sau khi engine tự lọc nội bộ (như legacy
bị lọc tại `ocr_router.py:298-299` trước khi row tồn tại —
`OUTPUT_PROVENANCE.md` tầng 1–2), adapter ghi `raw_access: "engine-filtered"`
vào ModelCard — **không tuyên bố truy được raw detection nếu engine không exposing**.

**6. Proposed tools and model candidates.**

| Kandid | Trạng thái dependency [verified] | Class |
|---|---|---|
| PP-OCR det (`PP-OCRv5_server_det`) | paddleocr 3.7.0 + paddlepaddle-gpu 3.2.2, checkpoint đã cache `~/.paddlex` (218 MB) | **MANDATORY (primary)** |
| DBNet++ | paddlex 3.7.2 installed — DBNet++ là họ model của PaddleX; checkpoint cần xác minh tải được + API expose detection map | EXPERIMENTAL (benchmark alternative) |
| CRAFT | **không có** onnxruntime; torch 2.15.0+**cpu** + torchvision 0.29.2+cpu có sẵn → chạy CPU-only khả thi nhưng chậm; implementation (craft-text-detector…) chưa cài, chưa chọn | EXPERIMENTAL (secondary) — cần approval deps + quyết định device |

Quy tắc bắt buộc trước khi chốt: kiểm tra checkpoint availability (tải thật,
license, kích thước) + API compatibility (detection map trước khi engine tự
lọc) — kết quả kiểm tra ghi vào DECISION_LOG; không chốt model chỉ từ tên.

**7. Module boundaries.** `adapters/det/paddle_ppocr.py`,
`adapters/det/dbnetpp.py` (experimental), `adapters/det/craft.py`
(experimental); `stages/detect.py` điều phối. Legacy `PaddleReader`
(`paddle_engine.py:10`) được WRAP (AUDIT §5) — giữ nguyên workaround torch
preload (libiomp5md.dll, `paddle_engine.py:15-21`) và GPU probe
(`paddle_engine.py:22-34`).

**8. Control and routing logic.**
- Primary: chạy mọi ảnh có kế hoạch detect (mọi level).
- Targeted secondary: chỉ khi profile/plan chỉ định (vd: vùng chữ mật độ cao bị nghi
  miss trên drawing, ảnh blur nặng, text-probability hint thấp từ primary).
- Residual search: chỉ khi Phase 08/09 báo missing-text signal và budget cho phép.
- Engine pool giữ ≤ N detector đồng thời trong VRAM (ModelCard.resource);
  trần 8 GB VRAM là ràng buộc đã biết — không giả định mọi model cùng tồn tại
  một tiến trình GPU (constraint đề bài).

**9. Failure modes.** OOM khi 2+ detector cùng load; checkpoint tải thất bại
môi trường offline; private-API coupling kiểu D6 (`drawing.py:102-104` chạm
`paddlex_pipeline._pipeline.text_rec_model` — V2 adapter KHÔNG dùng đường riêng
tư này; nếu engine công khai không expose detection, ghi `raw_access` trung
thực); scale lệch làm score detector không so sánh được (chuyển Phase 04
calibration).

**10. Fallback behavior.** Secondary/residual lỗi → ghi event, tiếp tục với
primary. Primary lỗi toàn bộ → DEGRADED → LegacyCompatAdapter chạy
`open_ocr` legacy (B4 error contract nếu cả legacy lỗi).

**11. Dependencies on other phases.** Phase 00–02. Cho Phase 04 (candidates),
05 (redetection), 09 (residual).

**12. Unit tests.** Adapter contract với FakeDetector (card validation,
candidate schema, geometry trong hệ ảnh gốc); routing: secondary KHÔNG chạy
khi profile trung tính (test bất biến "không chạy mọi detector mọi ảnh");
budget engine-pool; lỗi adapter → event có đếm, không exception escape.

**13. Integration tests.** Primary-only trên sanity-20 (GPU): so số lượng
candidate vs số dòng legacy (proxy chất lượng detect, không phải accuracy);
đo VRAM 1-detector vs (nếu được duyệt) 2-detector; brotex.jpg: candidate tại
vùng chữ mật độ cao.

**14. Acceptance criteria.** Paddle det adapter hoàn tất + contract test xanh;
ModelCard cho mọi adapter (kể cả experimental, ghi rõ chưa validate); quyết
định secondary (CRAFT/DBNet++/không) có bằng chứng kiểm tra checkpoint+API,
ghi DECISION_LOG chờ duyệt; không model experimental nào mặc định bật.

**15. Explicit out-of-scope.** Arbitration (Phase 04); recognition; train/fine-
tune detector; GoogleReader (dormant, AUDIT D14 — removal là quyết định riêng);
dùng private PaddleX API.

---

## Phase 04 — Detection Arbitration (MANDATORY)

> **Amendment 6 (duyệt 18/12/2026):** Arbitration phải xử lý duplicates đến
> từ các **tile và scale khác nhau kể cả khi chỉ dùng một detector**
> (cross-tile/cross-scale merges) — không chờ multi-detector để có việc làm.

**1. Objective.** Ghép quan hệ giữa candidates: polygon IoU + intersection-
over-smaller-area (IoS); duplicate grouping; containment; partial overlap;
complementary fragments; independent; over-merged; one-to-many / many-to-
many matching; confidence calibration interface. Bảo toàn candidates gốc.
Cấm union vô điều kiện hoặc NMS làm chiến lược arbitration duy nhất.

**2. Input data.** DetectorCandidate list (Phase 03, từ 1..n detector/scale);
ScalePlan (tile/merge zone); ImageProfile.

**3. Output data.** `ArbitratedDetections`:
```python
{"groups": [{"group_id", "representative": CandidateId, "members": [...],
             "relation_matrix": {...}, "confidence_pool": [...]}],
 "relations": [{"a", "b", "type": "duplicate|containment|partial|complement|
                 independent|over_merge_suspect", "iou": float, "ios": float}],
 "dropped": [] }        # KHÔNG có drop im lặng — "dropped" chỉ là relation
                        # loại trùng có rationale, candidate gốc vẫn trong evidence
```

**4. Responsibilities.** Tính quan hệ + lập nhóm + gắn nhãn quan hệ; KHÔNG
quyết định text nào đúng (Phase 07/08), KHÔNG xóa candidate.

**5. Algorithms.** [proposed] Ma trận IoU/IoS; union-find trên predicate quan
hệ (ngữ nghĩa tương tự legacy `regions.group_boxes` — WRAP semantics, thresholds
từ calibration không phải hằng số bịa); containment có phân biệt "box cha chứa
text con" (over-merge suspect → cờ cho Phase 05 tách lại) vs "cùng dòng khác
fragment" (complement); 1-n/many-many matching giữ mọi cặp có ý nghĩa thay vì
greedy bỏ phần dư (bài học D4: ba lớp dedupe với ngữ nghĩa khác nhau).
**Calibration interface**: `ConfidenceCalibrator` protocol (raw→calibrated,
per model+task) — implementation nhận dữ liệu từ Phase 07 benchmark; Phase 04
chỉ định nghĩa interface + lưu pool, không tự đặt weight/score.

**6. Proposed tools and model candidates.** Không model. numpy 2.3.5;
**shapely 2.2.0 + pyclipper 1.4.0 đã installed** [verified .venv-gpu] cho
polygon ops (intersection, buffer) — dùng thay vì tự viết hình học ở những chỗ phù hợp;
ghi rõ trong ModelCard nội bộ rằng shapely/pyclipper là
dependency đã có sẵn, không phải dependency mới.

**7. Module boundaries.** `arbitration/detection.py`; geometry helpers dùng
`geometry.py` (Phase 02) + shapely/pyclipper.

**8. Control and routing logic.** Arbitration chạy sau mỗi đợt detect
(primary, rồi targeted secondary, rồi residual) — incremental: nhóm mới có thể
hợp nhất vào nhóm cũ, quan hệ ghi lại. Group chưa ổn định khi còn detector
chưa chạy → controller không cho qua Phase 05 khi còn phát hiện pending.

**9. Failure modes.** Score hai detector không cùng thang → quan hệ duplicate
sai (giải: IoS hình học trước, score sau; calibration gate khi cần so score);
fragment nổ trên drawing dày (giới hạn group size + budget); over-merge bị
nuốt thành duplicate (predicate containment riêng bắt buộc).

**10. Fallback behavior.** Một detector → groups pass-through (arbitration
rỗng, hợp lệ). Lỗi arbitration → phát hiện giữ nguyên trạng "independent"
+ flag review_required (không drop).

**11. Dependencies on other phases.** Phase 02–03; cấp phát cho 05, 07, 09.
Calibration data từ Phase 07 (vòng lặp phản hồi — interface định nghĩa từ
Phase 04).

**12. Unit tests.** Cặp hình học tổng hợp: duplicate (IoU/IoS cao), containment
2 chiều, partial, complement (sát nhau cùng baseline), independent, over-merge
suspect (box lớn chứa 2 dòng); bất biến **không mất candidate** (mọi input id
tồn tại trong evidence); deterministic thứ tự nhóm.

**13. Integration tests.** Sanity-20 primary-only: thống kê quan hệ trên
candidates thật; (khi secondary được duyệt): duplicate rate giữa hai detector
làm bằng chứng quyết định calibration.

**14. Acceptance criteria.** Mọi relation type có test; candidate gốc truy
ngược được 100%; CalibrationInterface tồn tại + được ghi vào evidence pack;
test cấm chiến lược "union-only": nhóm không được sinh chỉ bằng IoU ngưỡng
cố định mà không qua relation classification.

**15. Explicit out-of-scope.** Tái cấu trúc line (Phase 05); thu thập dữ liệu
calibration (Phase 07 + cần GT); đọc text.

---

## Phase 05 — Text Region Reconstruction (MANDATORY)

> **Amendment 4 (duyệt 18/12/2026):** Reconstruction fragment phải validate
> **group-level consistency** (baseline/angle/gap nhất quán của cả nhóm sau
> khi gộp), không chỉ dựa vào connected components hay graph connectivity bắc
> cầu — transitively connected ≠ cùng dòng chữ.

**1. Objective.** Gom fragment thành vùng chữ: spatial fragment matching;
graph-based text-line reconstruction; baseline + angle consistency; normalized
gap analysis; layout constraints; adaptive boundary expansion; local
redetection; candidate region generation. Bảo toàn ứng viên original/merged/
expanded. Chống gộp sai qua dòng/cột/ô bảng không liên quan.

**2. Input data.** ArbitratedDetections (Phase 04); ImageProfile (ước lượng
x-height/font size cho gap normalization); ảnh gốc (cho expansion/redetection).

**3. Output data.** `list[RegionCandidate]`:
```python
{"region_id", "polygon", "baseline": [[x,y],[x,y]], "angle": float,
 "members": [CandidateId...],
 "origin": "original"|"merged"|"expanded",
 "expansion": {"reason": str, "redet_candidate_ids": [...]} | None,
 "layout_role": "line"|"label"|"table_cell_suspect"|"unknown",
 "confidence_to_merge": float}
```

**4. Responsibilities.** Chỉ hình học + nhóm; KHÔNG đọc/đổi text (members
giữ text gốc của Phase 03/04); expansion có thể gọi lại detect adapter
( trong budget) nhưng kết quả là candidate mới, không ghi đè.

**5. Algorithms.** [proposed]
- *Baseline/angle fitting*: fit đường thẳng trên tâm members của nhóm;
  predicate cạnh đồ thị: Δangle ≤ ε1, Δbaseline-offset ≤ ε2, gap chuẩn hóa
  (gap / ước lượng x-height) ≤ ε3 — ε hiệu chuẩn từ corpus (Phase 01 phân bố),
  không hằng số tự chế.
- *Graph reconstruction*: đồ thị có hướng theo trục đọc; thành phần liên thông
  → line ứng viên; cạnh "complement" của Phase 04 là nhiên liệu chính.
- *Layout constraints*: projection profile phát hiện cột (candidate); vùng
  bảng dense (lưới đường/khung) → đánh dấu `table_cell_suspect`, KHÔNG tự
  gộp qua vách (bài học trực tiếp từ các regression gộp dòng của legacy —
  memory `ocr-region-pipeline` "bẫy det-gộp-dòng").
- *Adaptive expansion*: line kết thúc sát biên tile/ảnh hoặc gap bất thường →
  expand polygon + local redetection (Phase 03 adapter, budget có kiểm).
- Tiền lệ legacy để tham chiếu hành vi (KHÔNG import chạy trực tiếp):
  `word_review.reading_order` (adjacent reorder ≤80 rows — `word_review.py:117`),
  `regions.detect_blocks` (union-find grouping — `regions.py:38`).

**6. Proposed tools and model candidates.** Không model mới. numpy +
shapely/pyclipper [verified installed]; scikit-image 0.26.0 [verified
installed] khả dụng cho connected-components/morphology nếu cần (ghi
ModelCard nội bộ).

**7. Module boundaries.** `arbitration/reconstruction.py`; gọi detect adapter
qua interface của Phase 03 (không import trực tiếp adapter).

**8. Control and routing logic.** Số expansion/region bị chặn bởi
`budgets.max_variants_per_region` và ledger thời gian; mọi merge/expansion ghi
decision + member ids. Region không ổn định → giữ làm "independent" + flag
(10 fallback).

**9. Failure modes.** Gộp sai 2 cột sát nhau; gộp qua ô bảng; line cong/
đường dẫn (curved baseline) không fit được thẳng; text dọc (vertical);
expansion loop (expansion → detect → expansion lại — cấm không có budget ledger).

**10. Fallback behavior.** Fit/thử nghiệm gộp lỗi → members giữ nguyên trạng
fragment độc lập, `confidence_to_merge` thấp, Phase 07 recognize từng fragment.

**11. Dependencies on other phases.** Phase 02 (CoordinateMapper), 03
(redetection), 04 (relations). Cho Phase 06 (region crops), 07 (routing per
region), 10 (layout).

**12. Unit tests.** Line tổng hợp có fragment + gap chuẩn hóa → gộp đúng;
hai cột song song sát nhau → KHÔNG gộp (test barrier); lưới ô bảng →
table_cell_suspect không merge ngang vách; expansion một lần rồi dừng
(budget test); bất biến origin: mọi RegionCandidate truy được về members gốc.

**13. Integration tests.** Drawing density cao (brotex.jpg, sd_opt2_ouptput2.tif
— cả hai empty-output của sanity-20): số region sinh ra + spot-check bởi người
trên ảnh gốc (ghi PROGRESS; không tự kết luận đúng/sai vì chưa có GT).

**14. Acceptance criteria.** Mọi predicate ε có nguồn (legacy constant đã
measure / calibration corpus / quyết định người) — không số bịa; test chống
false-merge đầy đủ 4 tình huống (cột, ô, dòng vô quan, tile seam); expansion
luôn để lại dấu vết.

**15. Explicit out-of-scope.** Reading order toàn trang (Phase 10); mô hình
bảng đầy đủ (Phase 10 experimental); recognition; sửa text.

---

## Phase 06 — Adaptive Region Preprocessing (MANDATORY)

> **Amendment 5 (duyệt 18/12/2026):** Preprocessing thích ứng phải dùng
> **region-level quality profiles** (đầu ra local quality của Phase 01) bên
> cạnh global image profile — chọn biến thể theo chất lượng cục bộ tại vùng,
> không chỉ theo thuộc tính toàn ảnh.

**1. Objective.** Trích vùng ở độ phân giải gốc; perspective rectification;
deskew; tăng tương phản; giảm nhiễu; sharpening; làm mỏng/đậm nét chữ;
upscaling thích ứng; sinh **biến thể** preprocessing. Không bao giờ ghi đè
evidence gốc; output là derived evidence; pixels tái sinh không phải bằng
chứng của text gốc.

**2. Input data.** RegionCandidate (Phase 05) + ảnh gốc qua EvidenceStore;
ImageProfile (blur/contrast/noise) chọn biến thể.

**3. Output data.** `list[PreprocessedVariant]`:
```python
{"variant_id", "derived_from": RegionId|ImageId,
 "op": "crop_original|rectify|deskew|contrast|denoise|sharpen|thin|thicken|upscale",
 "params": {...}, "image_ref": sha256, "scale": float,
 "quality_after": {...}, "is_evidence_of_text": False}
```
(`is_evidence_of_text=False` là bất biến — rules 1.5.)

**4. Responsibilities.** Sinh biến thể + metadata; chính sách chọn biến thể
từ profile; không nhận dạng, không kết luận.

**5. Algorithms / reuse (theo AUDIT §5).**
- `deskew.rectify_line` (`deskew.py:7`) — **KEEP**, wrapper mỏng; ghi nhớ quy
  ước legacy: deskew giữ bbox gốc, content từ crop rectified (`deskew.py:20`)
  — V2 ghi cả bbox gốc lẫn transform để không lặp lại mơ hồ D9.
- `enhance_region.enhance/text_scale` (mục tiêu ~48px text height) — **KEEP
  như policy object**; `sharpen` hiện là no-op stub có chủ đích
  (`enhance_region.py:25-31`, revert autocontrast+unsharp ngày 17/12) → V2 đặt
  sharpen là **plug-in có cờ**, mặc định theo hành vi legacy đã đo; không tự
  ý khôi phục thuật toán đã bị revert mà không có A/B mới.
- Mẫu D2 (6 bản copy crop→resize→psm7) — hợp nhất thành MỘT utility
  `variants.py` trong `core/aero` (legacy không sửa); tham số mỗi vị trí legacy
  là dữ liệu tham chiếu, không phải chuẩn.
- Upscaling thích ứng: theo x-height mục tiêu từ profile (chính sách 48px
  legacy làm điểm neo); super-resolution GAN: KHÔNG đề xuất trong V2 (experimental
  xa, cần approval riêng).
- Denoise: verdict lịch sử = **loại** cho CAD (memory `ocr-denoise-ab-test`:
  xói mòn nét CAD) — chỉ bật theo profile (blur cao + không phải drawing-like),
  không mặc định.

**6. Proposed tools and model candidates.** Pillow/numpy; cv2 khi cần
(rủi ro 3 distribution — AUDIT §6; nếu dùng, pin hành vi qua wrapper
`cv_compat.py` và ghi ModelCard). Không model mới mandatory.

**7. Module boundaries.** `stages/preprocess.py` + `reuse/legacy_enhance.py`,
`reuse/legacy_deskew.py` (wrappers).

**8. Control and routing logic.** Số biến thể/region ≤
`budgets.max_variants_per_region`; profile-driven selection (bảng policy:
profile metric → op set, ghi nguồn từng entry); biến thể nào được Phase 07
dùng do router quyết định (thường: original + 1-2 biến thể tốt nhất).

**9. Failure modes.** Enhancement tạo nét giả (artifact thành "chữ"); thin
xóa font mảnh; thick làm dính chữ sát nhau; upscale thổi phồng confidence
engine; memory khi crop vùng lớn từ ảnh cực lớn (giới hạn pixel crop).

**10. Fallback behavior.** Op lỗi/timeout → bỏ biến thể đó, giữ
`crop_original`; không có biến thể nào chạy được → Phase 07 nhận crop gốc.

**11. Dependencies on other phases.** Phase 01 (profile), 02 (CoordinateMapper
cho rectify), 05 (regions). Cho Phase 07 (variants đầu vào), 09 (recovery).

**12. Unit tests.** Bất biến: ảnh gốc byte-unchanged sau mọi op (test hash);
variant hash deterministic (cùng params → cùng hash); deskew angle round-trip
(geometry test có sẵn kiểu `tests/test_ocr_deskew.py` — port + mở rộng);
max_variants được tôn trọng; `is_evidence_of_text` luôn False (type test).

**13. Integration tests.** Sinh biến thể trên 6 empty-output items của
sanity-20 + subset mờ/nhiễu; ghi thống kê số biến thể/ảnh + thời gian (dữ
liệu calibration cho policy).

**14. Acceptance criteria.** Policy table có nguồn từng dòng; mọi op là reuse
đã kiểm hoặc op thuần hình học mới có test; không op nào mặc định bật denoise/
sharpen-algorithm-mới trên drawing-like ảnh.

**15. Explicit out-of-scope.** Super-resolution GAN; inpainting; thay thế
thuật toán legacy đã revert (cần A/B riêng); sửa `core/ocr/enhance_region.py`.

---

## Phase 07 — Multi-Engine Recognition (baseline MANDATORY; khác experimental)

**1. Objective.** Rec adapters: PaddleOCR rec (baseline), VietOCR (khi có lợi
— verdict lịch sử còn mở), Tesseract (secondary tái sử dụng), TrOCR/PARSeq
(experimental, cần benchmark). Region-level routing; sinh candidates;
character alignment; recognition agreement; confidence calibration; xếp hạng
candidates theo bằng chứng. **Cấm so sánh trực tiếp confidence chưa hiệu chuẩn
giữa các engine.**

**2. Input data.** RegionCandidate + biến thể (Phase 05–06); engine pool
(Phase 00 ModelAdapter); profile (ngôn ngữ hint, loại vùng).

**3. Output data.** `list[RecCandidate]`:
```python
{"rec_id", "region_id", "engine", "model_card_version", "text",
 "confidence_raw", "confidence_calibrated": float|None,
 "alignment": {"vs_best": float|None, "method": "edit_distance_folded"},
 "agreement_group": str|None, "variant_ref": str|None, "language_hint": str}
```

**4. Responsibilities.** Nhận dạng + routing + agreement; KHÔNG sửa text
(việc Phase 08), KHÔNG quyết định row cuối (controller).

**5. Algorithms.** [proposed]
- *Routing*: rule từ profile + region role (drawing/identifier → engine ưu
  tiên technical; hint vie → engine có charset tiếng Việt đầy đủ; hint eng →
  tesseract eng/paddle latin). Routing log lý do vào evidence.
- *Character alignment*: khoảng cách chỉnh sửa trên skeleton bỏ dấu —
  **reuse `correction_rules.distance` (KEEP, AUDIT §5)**; lưu ý D1: 5+ biến thể
  normalizer khác nhau — V2 dùng MỘT `textutil.fold` duy nhất (port có test,
  không import lan man); alignment chỉ dùng cho agreement/ranking, không sửa text.
- *Agreement*: nhóm candidates theo alignment gần 0; majority vote core
  **REFACTOR từ `ensemble.merge_line`** (AUDIT §5: tách voting khỏi
  `_dictionary_fix` — dictionary là chuyện Phase 08).
- *Calibration*: thu cặp (engine, confidence_raw, correctness) khi có GT
  (chặn bởi annotation — PROGRESS); fit mapping đơn điệu (isotonic/Platt —
  chọn theo dữ liệu, không tiền định); **trước khi có calibration data,
  `confidence_calibrated=None` và mọi so sánh cross-engine chỉ dùng agreement/
  hình học, không dùng raw score** (bất biến có test).
- *Xếp hạng evidence-based*: điểm xếp hạng = tổ hợp (agreement size,
  calibrated confidence khi có, state rules) — công thức ghi trong config,
  weight mặc định = neutral cho tới khi benchmark; không weight tự chế.

**6. Proposed tools and model candidates.**

| Engine | Trạng thái [verified] | Class |
|---|---|---|
| Paddle rec (`latin_PP-OCRv5_mobile_rec`, `PP-OCRv5_server_rec`) | installed + cache `~/.paddlex`; charset: latin mobile — tiếng Việt có dấu cần kiểm chứng kỹ (lịch sử ensemble mobile/server complement nhau — `paddle_engine.py:6` comment) | **MANDATORY baseline** |
| Tesseract (`vie`+`eng`) | binary tự tìm PATH/Program Files (`tesseract_engine.py:12-22`); reuse `TesseractReader` **KEEP** | **MANDATORY (secondary)** |
| VietOCR 0.3.13 | installed `.venv-gpu` nhưng **undeclared**; weights qua `SILVER_VIETOCR_WEIGHTS` (`ocr_router.py:127`, `hybrid_review.py:49-63`); giá trị chưa từng A/B trong repo (AUDIT §10.2 mở) | **CANDIDATE** — quyết định sau benchmark |
| TrOCR, PARSeq | `transformers` CHƯA cài; torch chỉ +cpu → GPU cần CUDA torch (đập trộn dependency lớn); checkpoint cần tải + VRAM | **EXPERIMENTAL** — chỉ sau approval deps riêng, không trong tiến trình GPU chung với paddle cho tới khi đo VRAM |

**7. Module boundaries.** `adapters/rec/paddle_rec.py`,
`adapters/rec/tesseract.py`, `adapters/rec/vietocr.py` (candidate),
`adapters/rec/trocr.py`/`parseq.py` (experimental stubs CHỈ sau approval —
Phase 00–06 không tạo stub rỗng, rules 6.4).

**8. Control and routing logic.** Engine pool: tối đa k engine/region theo
profile + budget; thứ tự chạy: baseline trước → engine bổ sung chỉ khi
agreement yếu hoặc region khó (drawing, blur, mixed) — không chạy mọi engine
mọi vùng (đối lập với legacy ensemble chạy 3 engine mọi dòng — D11/D12 chi phí).
VRAM guard: pool không vượt `budgets.vram_mb`; giải phóng theo LRU (Phase 11).

**9. Failure modes.** Đùng VRAM khi nhiều engine (D12: legacy đã có 3 instance
PaddleOCR cùng lúc, chưa đo peak trong repo); temp-PNG I/O storm
(`paddle_engine.py:54-57` — adapter V2 nên chuyển numpy array nếu API cho phép,
đo lại); charset limit (latin rec mất dấu tiếng Việt); traineddata tesseract
thiếu ngôn ngữ trên máy deploy; offline checkpoint.

**10. Fallback behavior.** Engine lỗi → engine còn lại + event; tất cả rec lỗi
→ DEGRADED → legacy fallback. Không có engine nào chạy được vùng →
`unreadable` + review_required (không bịa text).

**11. Dependencies on other phases.** Phase 00–06; calibration cần GT
(ANNOTATION_FORMAT pipeline) — có thể chạy không calibration với
`confidence_calibrated=None`.

**12. Unit tests.** Adapter contract; router deterministic + log lý do;
alignment trên skeleton fold (test port từ tests legacy về normalizer nhất quán
— khắc phục D1); bất biến: không có phép so sánh raw-confidence cross-engine
nào trong code (test grep-style trên module + test hành vi: hai engine cùng
input khác score → ranking không đổi khi chưa calibration); vote core không
kèm dictionary fix (tách bạch theo AUDIT §5).

**13. Integration tests.** Sanity-20 GPU: latency/VRAM từng engine + pool;
agreement statistics trên 15 raster items (chưa cần GT); So sánh hợp nhất
vs legacy rows trên fixture (số lượng, không phải chất lượng).

**14. Acceptance criteria.** Paddle+tesseract adapters complete với ModelCard
(day đủ languages/charset/limits/resource); policy engine-selection có nguồn;
calibration interface + đường thu thập dữ liệu rõ (chặn vì chưa có GT — ghi
PROGRESS); mọi model experimental mặc định OFF.

**15. Explicit out-of-scope.** Dictionary/semantic correction (Phase 08);
fine-tune; dependency mới chưa approval; GPU-CUDA torch migration (quyết định
hạ tầng riêng); so sánh accuracy giữa engines (chưa có GT — không fabricate).

---

## Phase 08 — Text Quality and Semantic Verification (MANDATORY; LLM gates MANDATORY)

**1. Objective.** Visual text-presence validation; garbage-text detection;
Unicode normalization; text-type classification; lexical verification;
semantic verification; domain validation; protected-token handling; correction
candidate generation; evidence-based correction verification. Tái sử dụng
safety gates của legacy. Dictionary/LLM chỉ được **đề xuất**, không ghi đè
im lặng; bảo toàn spelling gốc (kể cả typo thật của tài liệu).

**2. Input data.** RecCandidates + agreement groups (Phase 07); RegionCandidate
+ variants (hình ảnh cho re-check); profile; protected-term source
(`correction_dictionary.json` — KEEP/extend, hợp nhất `ensemble.TERMS` theo
AUDIT §9.3); LLM local (Ollama qwen3.5:4b — đã chạy, có audit path
`SILVER_OCR_LLM_AUDIT`).

**3. Output data.** Row ứng viên cuối + `CorrectionProposal`:
```python
{"proposal_id", "rec_id", "proposed_text", "evidence": [{"kind": "reread_crop|
  vote|dictionary|llm|protected_token", "ref": ..., "strength": ...}],
 "gate": str (tên gate đã chạy), "state_after": "verified"|"corrected"|
 "review_required", "before": str}
```
+ `ProtectedTokenReport` + `TextTypeLabel` (document|handwritten|drawing|
identifier|table|unknown — classification, không phải quyết định).

**4. Responsibilities.** Phán quyết chất lượng text; sinh proposals có bằng
chứng; KHÔNG tự ghi đè (controller áp dụng proposal qua state rules).

**5. Algorithms / reuse.**
- *Visual presence validation*: re-read crop ở variant tốt nhất bằng engine
  khác engine đã nhận dạng (cross-engine confirmation) — mẫu gate của
  `ocr_diacritic` zoom-demote ensemble-conflict (`ocr_diacritic.py:320-346`).
- *Garbage detection*: heuristic legacy ported (alnum ratio, n-gram hợp lý
  vi/en, độ dài bất thường theo region size); không LLM cho bước này.
- *Unicode normalization*: NFC + ghi log — lưu ý mâu thuẫn đã biết: downstream
  `normalize_record` (`unicode_normalizer.py:15-28`) tự NFC lại mọi chunk
  không cần provenance check [verified]; V2 NFC trước để row nhất quán, và ghi
  DECISION_LOG về việc downstream sẽ NFC lần nữa (lossless với text đúng NFC).
- *Lexical*: `correction_rules.technical_match/suggestions/distance` — **KEEP**
  (AUDIT §5 "natural seed for V2's guard layer").
- *Semantic*: LLM **constrained mode** — lexicon corpus sinh ứng viên, LLM chỉ
  chọn trong bảng (mẫu đã duyệt: memory `semantic-review-constrained-mode`,
  thay thế free-form edits sau sự cố hallucinate 17/12/2026). Cấm LLM tự do
  sinh text thay thế.
- *Protected tokens*: tên riêng, mã số, số, ngày, đơn vị, ký hiệu kỹ thuật —
  từ dictionary + regex domain; token protected không được sửa trừ bằng chứng
  ảnh độc lập (re-read đồng thuận); gate `_KNOWN_GOOD` veto +
  `check_diacritic`/`check_fill` port từ `ocr_diacritic.py` (KEEP gates,
  AUDIT §5; tests mẫu: `tests/test_llm_diacritic.py`).
- *Evidence-based correction verification*: proposal chỉ thành `corrected`
  khi: gate skeleton/digits/punctuation invariant giữ (mẫu `_safe_change`,
  `text_correction.py:428-440`) + bằng chứng ảnh (re-read/vote) + trước/sau
  lưu trong evidence. Source typo KHÔNG sửa.

**6. Proposed tools and model candidates.** Ollama local `qwen3.5:4b`
[verified running per env memory; 9b đã đánh giá và loại — memory
`ocr-9b-ab-verdict`]; `correction_dictionary.json` + `correction_rules`
[verified]; VLM query (`core/ai/vlm_reader.py` — AUDIT §5 INVESTIGATE:
consolidate với ocr_diacritic trong V2, chọn MỘT đường sở hữu LLM repair —
quyết định mở, DECISION_LOG).

**7. Module boundaries.** `stages/verify.py` + `adapters/verify/{presence,
garbage,lexical,semantic}.py` + `adapters/llm/ollama.py` (wrap client hiện
hữu, không mở endpoint mới — redirect đã chặn `ai_client.py:9-19`).

**8. Control and routing logic.** Verify chạy trên mọi row trước khi vào
Phase 09/10; proposal có budget LLM calls (`budgets.llm_calls`, mặc định 0 =
chỉ lexical/visual gates); LLM chỉ bật khi cờ + budget; mọi proposal qua
controller, không stage nào tự ghi final rows.

**9. Failure modes.** LLM hallucination (lịch sử: CUÓN/CUỐN noise, dictionary
regressions batch30 19→12 sửa — memories); overcorrection chain (D13); protected
token bị "sửa" thành hợp lý hơn nhưng sai thực tế; garbage detector false
positive trên font lạ/mã kỹ thuật.

**10. Fallback behavior.** Gate lỗi/thiếu bằng chứng → giữ candidate tốt nhất
với state `review_required` (không nâng verified, không drop row).
LLM không dùng được/lỗi → chạy gates không-LLM, ghi event (không latch-off toàn
tiến trình như legacy image_reader — bài học D8/global latch).

**11. Dependencies on other phases.** Phase 07 (candidates), 05–06 (crops cho
re-read); calibration của gates cần GT một phần (agreement-based gates chạy
được không cần GT).

**12. Unit tests.** Port + mở rộng tests gates legacy (test_llm_diacritic
style); protected-token bất biến (mọi proposal đụng token → cần evidence
kind "reread_crop" hoặc "vote"); proposal không-gate → không thành corrected;
constrained-mode: LLM output ngoài lexicon bị từ chối (test); NFC idempotent.

**13. Integration tests.** Sanity-20 + brotex/drawing items: proposal stats
(kinda evidence); audit jsonl tương thích pattern `SILVER_OCR_LLM_AUDIT`
(đường dẫn + schema ghi rõ trong PROGRESS khi bật).

**14. Acceptance criteria.** Mọi đường sửa text có: before/after + gate name +
evidence refs trong evidence pack (test bất biến); không LLM-free-form path
nào tồn tại trong code V2; dictionary hợp nhất (một nguồn terms) hoặc quyết
định giữ hai nguồn có lý do ghi DECISION_LOG.

**15. Explicit out-of-scope.** Grammar/rewrite/dịch; normalize spelling gốc;
thay thế `core/processing/text_correction.py` ( downstream — xem Phase 11
mutation-guard); LLM cloud/external (chỉ local Ollama, redirect blocked).

---

## Phase 09 — Occlusion and Missing Text Analysis (MANDATORY phân tích; recovery một phần EXPERIMENTAL)

> **Amendment 3 (duyệt 18/12/2026):** Recovery **từ pixels ảnh gốc** (visual
> recovery: local redetection, preprocessing variants) có thể đạt state
> `verified` sau khi qua evidence validation (re-read đồng thuận / gate).
> **Context-only reconstruction** (suy từ ngữ cảnh, không đọc pixels) vẫn LUÔN
> `inferred`, không bao giờ được nâng lên verified.

**1. Objective.** Phân biệt: detector omissions, boundary clipping, blur-
related information loss, partial occlusion, fully opaque occlusion. Spatial
gap analysis; visual recovery; local redetection; contextual reconstruction;
explicit uncertainty. Tách observed vs inferred; opaque occlusion không bao
giờ thành "visually recovered" khi thiếu bằng chứng độc lập.

**2. Input data.** Rows đã verify (Phase 08); RegionCandidate + layout hints
(Phase 05/10 context pass); profile; budget deep-recovery.

**3. Output data.** `MissingTextReport`:
```python
{"region_gaps": [{"gap_id", "between": [RegionId...], "expected_text": bool,
  "classification": "detector_omission"|"boundary_clipping"|"blur_loss"|
                    "partial_occlusion"|"opaque_occlusion"|"unknown",
  "evidence": [...]}],
 "recovery_candidates": [{"text", "state": "inferred"|"review_required",
                          "method": "redetection"|"variants"|"contextual",
                          "confidence_note": str}],
 "uncertainty": {...}}
```

**4. Responsibilities.** Giải thích khoảng trống + thử phục hồi có kiểm soát;
visual recovery từ pixels ảnh gốc có thể đạt `verified` sau evidence validation
(Amendment 3); context-only reconstruction luôn `inferred`; không gì thành
`observed` (observed chỉ là đọc trực tiếp, không qua suy luận).

**5. Algorithms.** [proposed]
- *Gap analysis*: dự đoán dòng tiếp theo từ baseline model Phase 05 (line
  extension theo angle/spacing đã fit); khoảng trống giữa members/nhóm hoặc
  giữa các line trong khi layout dự đoán còn dòng → gap ứng viên. Legacy tiền
  lệ: `vietnamese_retry.GAPS` regex (hardcode theo file cụ thể — D7; V2 chỉ
  tham khảo ý tưởng "regex-driven re-read", không port hằng số).
- *Classification*: clipping = region sát biên ảnh/tile; blur_loss = local
  quality metric (Phase 01) thấp tại vùng; occlusion = khối đồng nhất/texture
  lớn đè vùng chữ dự kiến (morphology candidate + tùy chọn VLM query qua
  Ollama hiện hữu — experimental).
- *Visual recovery*: local redetection với context mở rộng (Phase 03, trong
  budget deep) + preprocessing variants (Phase 06).
- *Contextual reconstruction*: suy từ line kề (từ vựng/domain) — state LUÔN
  `inferred`, kèm `confidence_note`; cấm trộn vào text observed khi export.

**6. Proposed tools and model candidates.** numpy/cv2 (cv2-risk như Phase 06);
scikit-image morphology [verified installed]; VLM query qua adapter LLM hiện
hữu (experimental). Không model mới bắt buộc.

**7. Module boundaries.** `stages/recovery.py`; chỉ chạy khi level=deep hoặc
controller nhận missing-text signal từ Phase 08.

**8. Control and routing logic.** Budget riêng (số redetection/region, số LLM
call); mọi recovery có ledger; sau recovery → quay lại Phase 08 verify cho
candidates mới (vòng có giới hạn, không vòng lặp tự do).

**9. Failure modes.** Áp lực fabricate (mô hình điền chữ hợp lý vào vùng mờ);
opaque occlusion (tem, chữ ký, che phủ đặc) bị "phục hồi" sai; gap analysis
bùng nổ trên drawing dày; contextual reconstruction thành bịa có chủ đích.

**10. Fallback behavior.** Không đủ budget/bằng chứng → gap được ghi
`unreadable` + `review_required`, không recovery. Đây là kết quả HỢP LỆ và
được báo cáo trung thực.

**11. Dependencies on other phases.** Phase 03/05/06/07/08. Feeds Phase 10
(arbitration cuối + layout).

**12. Unit tests.** Phân loại trên composite tổng hợp (ảnh dán chữ + che
khối đặc / làm mờ cục bộ / cắt biên) — thứ tự classification đúng; bất biến
inferred không nâng cấp (property test trên mọi path recovery); budget cap.

**13. Integration tests.** 6 empty-output items của sanity-20 là case study
đầu tiên: mỗi item nhận MissingTextReport + kết luận cần người xác minh
(quy trình `investigate` của bench harness + GT annotation) — KHÔNG tự kết
luận "ảnh không chữ" từ kết quả V2 (constraint đề bài + OUTPUT_PROVENANCE).

**14. Acceptance criteria.** 5 loại classification có test + định nghĩa viết;
mọi recovery candidate mang state inferred/review_required (test); report cho
empty-output items sinh được thật trên sanity-20.

**15. Explicit out-of-scope.** Inpainting tổng hợp chữ; document unwarping 3D;
OCR vùng che phủ đặc "nhìn xuyên" (cấm về nguyên tắc evidence); sửa ảnh gốc.

---

## Phase 10 — Global Controller and Layout Reconstruction (MANDATORY)

**1. Objective.** State machine đầy đủ; conditional routing; global + per-stage
retry budgets; cancellation; timeout; candidate arbitration; final
verification; reading-order reconstruction; paragraph grouping; column/table
structure handling. Controller foundation có từ Phase 00, hoàn thiện ở đây.
Controller là quyền quyết định cuối cùng; review pass độc lập không ghi đè
text đã accepted.

**2. Input data.** Toàn bộ output stage 01–09; AeroConfig; budgets ledger.

**3. Output data.** Final ordered rows (schema tương thích B2) + EvidencePack
đóng gói + `ExecutionReport` (level đã dùng, stage times, budget tiêu thụ,
degradation events, recovery stats, review_required counts).

**4. Responsibilities.** Điều phối + trọng tài cuối + layout; là module
DUY NHẤT được ghi final rows (rules ARCHITECTURE §3).

**5. Algorithms.** [proposed]
- *Reading order*: nền legacy = sort theo (y,x) toàn cục (`pdf_reader.py:84-87`)
  + adjacent same-baseline reorder ≤80 rows (`word_review.py:117-120`) — giữ
  làm fallback; V2 thêm: cột tách bằng clustering trên trọng tâm regions +
  projection profile (candidate, tham số từ calibration); paragraph grouping
  theo gap-size + style stats (candidate). Table structure (ô, hàng, cột
  tường minh): **experimental, để sau** — corpus inspection chưa xác nhận
  nhu cầu (AUDIT §10.4 mở).
- *Final arbitration*: giữa candidates cùng region theo state rules
  (verified > corrected-with-evidence > inferred+review), agreement, và
  calibrated confidence khi đã có; không có calibration → hình học + agreement.
- *Final verification*: row cuối phải qua một lần verify presence/garbage
  nữa sau layout (layout có thể phát hiện row mồ côi/thiếu).

**6. Proposed tools and model candidates.** Không model; numpy; controller
pure Python (deterministic, test được không cần GPU).

**7. Module boundaries.** `controller.py` + `stages/layout.py`; cancellation
hook kiểm tại mọi ranh giới stage (seam hiện tại không có intra-image
cancellation — AUDIT §7); timeout → degrade mềm về best-so-far rows + flags.

**8. Control and routing logic.** Budget ledger toàn cục:
`image_seconds` cap, `stage_attempts` map, `llm_calls`, VRAM guard — hết
budget chuyển trạng thái hợp kế tiếp và ghi lý do (không chết giữa stage,
không vòng lặp). Level cap từ config; escalation một chiều có bằng chứng
(ARCHITECTURE §5). Cờ tắt từng stage → stage bỏ qua, ghi event.

**9. Failure modes.** Budget cấu hình sai làm đói deep path; ordering regress
trên drawing dày/multi-column; deadlock ledger; cancellation không phản hồi
vì stage dài không check point.

**10. Fallback behavior.** Layout/ordering lỗi → semantics sort legacy
(detection order / (y,x)) + flag. Controller lỗi không phục hồi được →
DEGRADED → legacy fallback toàn item (B4).

**11. Dependencies on other phases.** 01–09 (tổng hợp). Phase 11 dùng
ExecutionReport làm observability chính.

**12. Unit tests.** State machine đầy đủ (gồm ABORTED/DEGRADED/LEGACY_HANDOFF);
ledger arithmetic (cộng/trừ/expire đúng); cancellation tại mọi boundary
(tiêm cancel giữa các stage → dừng sạch, evidence đóng gói được); ordering
trên lưới tổng hợp (2 cột, 3 cột, bảng, caption dưới ảnh); bất biến
"stage không ghi final rows" (import-graph + runtime test).

**13. Integration tests.** Full V2 pipeline trên sanity-20 với flags off→on:
so rows count, latency, ExecutionReport; end-to-end timing report; test
đóng gói EvidencePack hash ổn định (chạy lại cùng input → cùng hash trừ timestamps).

**14. Acceptance criteria.** Controller là sole authority (test); budgets
quan sát được trong mọi report; mọi transition có decision log; suite xanh.

**15. Explicit out-of-scope.** Multi-page document flow; table structure đầy đủ
(TEDS-style); PDF native-text pipeline (pdf_reader giữ quyền — B3); UI.

---

## Phase 11 — Integration and Production Optimization (MANDATORY)

**1. Objective.** Legacy-compatible adapter hoàn chỉnh; feature flags; legacy
fallback; lazy model loading; model lifecycle; GPU memory management; batch
processing; caching; resource-aware execution; regression + benchmark đánh
giá; tương thích JSONL/export. Giữ nguyên hành vi bundled-runtime trừ khi có
quyết định sản phẩm tường minh.

**2. Input data.** V2 hoàn chỉnh (Phase 00–10); seam contract B1–B9;
baseline numbers trong LEGACY_BASELINE.md; bench harness 00b-3.

**3. Output data.** V2 production-ready sau cờ; `A/B report` (legacy vs V2,
một biến đổi — engine) với artifacts trong `data/benchmarks/`; tài liệu
vận hành (flag matrix,kill-switch, resource envelope).

**4. Responsibilities.** Bật an toàn; observability; tài nguyên; không đổi
hành vi mặc định (legacy vẫn mặc định cho tới A/B sign-off).

**5. Algorithms / thiết kế.**
- *Lazy loading + lifecycle*: engine chỉ load khi region đầu tiên cần nó;
  LRU release theo VRAM envelope (ModelCard.resource); bài học D12: legacy
  giữ 3 instance PaddleOCR suốt batch không release — V2 phải đo và có chính
  sách (không tuyên bố số chưa đo).
- *Batch*: gộp nhiều region vào một lần gọi engine khi adapter support
  (Paddle rec theo batch); tesseract subprocess giữ nguyên mô hình hiện hữu.
- *Cache*: key = (image sha256, region geometry hash, model_card_version,
  config hash) → kết quả detect/rec cache dưới `data/aero/cache` (gitignore);
  cache KHÔNG bao giờ bỏ qua verify/quality stage.
- *Resource-aware*: đọc VRAM/RSS thực tế trong tiến trình (paddle peaks,
  psutil — psapi blocked err 122 trên máy này [verified memory]); nvidia-smi
  sampling như benchmark harness; giới hạn song song khi chia sẻ GPU với
  Ollama (VRAM 8 GB trần đã biết).
- *Mutation guard (yêu cầu đề bài — chống downstream overwrite)*:
  [verified current risks] `clean_silver` coi row `stage=="ocr"` là eligible
  rewrite (`text_correction.py:955-981`; verified_encoding/glyph_map chỉ gate
  CAD recovery, KHÔNG bảo vệ OCR rows); rule+LLM proofread ghi đè
  `chunk["content"]` (`text_correction.py:1098-1202`, có guard digits/tech-
  token/line-count + rollback); `normalize_record` NFC-rewrite vô điều kiện
  mọi chunk (`unicode_normalizer.py:15-28`, gọi tại `text_correction.py:1203`
  và `ocr_review.py:59`); `merge_regions` drop rows không có before/after
  (`region_merge.py:39-78`); `image_reader` nuốt exception OCR → drop toàn bộ
  rows im lặng (`image_reader.py:53-54`).
  **Cơ chế đề xuất (không redesign module khác):**
  1. Row V2 verified mang `provenance.aero = {state, content_hash, evidence_ref}`.
  2. Một guard hook duy nhất đặt tại seam fill_silver/ocr boundary: với row có
     `provenance.aero`, mọi bước downstream được phép sửa phải ghi
     `provenance.downstream_edit = {stage, before, reason}`; sửa không ghi →
     phát hiện bằng content_hash mismatch khi export/validate (báo cáo, không
     chặn im lặng).
  3. NFC của `normalize_record` được chấp nhận là lossless-with-log (text V2
     đã NFC từ Phase 08) — ghi DECISION_LOG xin xác nhận thay vì sửa module.
  4. Mọi touchpoint ngoài `core/aero/` liệt kê trong completion report + cần
     duyệt (rules 3.9).

**6. Proposed tools and model candidates.** Bench harness (mở rộng config V2,
giữ artifact schema hiện hữu + thêm aero fields); psutil; nvidia-smi; không
model mới.

**7. Module boundaries.** `compat/` hoàn chỉnh; wiring seam duy nhất tại
`open_ocr` path (một điểm chạm duy nhất vào code hiện hữu ngoài `core/aero/` +
`tests/` + `docs/` — mọi điểm chạm khác phải được duyệt riêng).

**8. Control and routing logic.** Flag matrix: `SILVER_AERO_ENABLED` (tổng),
cờ từng stage, `level_cap`, bundled-runtime override (B9: `SILVER_BUNDLED_RUNTIME=1`
→ luôn legacy — [verified: `main.py:11-16` đặt cờ khi `runtime/node/node.exe`
tồn tại; `pipeline.py:489-497` ép Tesseract-only; Tesseract.exe không ship
trong repo, tự tìm PATH/Program Files — `tesseract_engine.py:12-22`). Kill-
switch toàn cục = đặt enabled=false, không cần rollback code.

**9. Failure modes.** VRAM contention với tiến trình GPU khác (Ollama);
memory leak qua batch dài (models không release); cache stale khi model đổi
(version trong key bắt buộc); flag matrix mâu thuẫn (precedence rõ: bundled >
kill-switch > stage flags > defaults); checkpoint offline trên máy deploy.

**10. Fallback behavior.** Per-image: V2 lỗi → legacy (đã thiết kế từ Phase
00); global: kill-switch; bundled: không bao giờ V2.

**11. Dependencies on other phases.** 00–10. Không phụ thuộc tính năng nào
được bật mặc định.

**12. Unit tests.** Adapter equivalence (V2-rows → schema check B2/B5/B6, kể
cả chuỗi "No OCR text passed the confidence filter."); cache key determinism
+ invalidation; flag matrix resolution (mọi tổ hợp, precedence test);
fallback trigger tests (engine thiếu, checkpoint lỗi, budget); mutation-guard:
row aero bị sửa không ghi downstream_edit → hash mismatch được phát hiện
(test với fake downstream stage).

**13. Integration tests.** A/B trên full corpus **sau phê duyệt** (một biến:
engine; cùng config/dataset theo quy tắc A/B đã duyệt): legs + artifacts theo
LEGACY_BASELINE.md §2; regression: suite 215+ xanh; export compatibility:
chunk shape `{chunk_no, page_number, content, content_no_marks?}`,
`split_image_ocr_results.mjs` string coupling, `ocr_review` provenance
stripping vẫn chạy đúng với rows V2.

**14. Acceptance criteria.** A/B report có artifacts thật (không số bịa);
parity: V2 không tệ hơn legacy trên failure rate/latency trừ khi có quyết
định đổi trade-off được ghi; improvement về empty-output/accuracy chỉ tuyên
bố khi có GT + benchmark; kill-switch + bundled override tested; mọi
touchpoint ngoài core/aero được liệt kê và duyệt.

**15. Explicit out-of-scope.** UI changes ngoài widget OCR (quyết định sản
phẩm); ship models vào bundle (quyết định sản phẩm — AUDIT §10.5 mở); xóa
GoogleReader/`pipeline/build/lib` (cleanup riêng sau V2 parity — AUDIT §9.6);
sửa text_correction/normalize_record/merge_regions (chỉ guard hook, không
redesign); đổi default sang V2 (chỉ sau A/B sign-off).

---

## Phần C — Xung đột giữa yêu cầu và hành vi repo đã verify

| # | Yêu cầu đề bài | Hành vi repo [verified] | Xung đột | Phương án đề xuất |
|---|---|---|---|---|
| X1 | "Preserve original OCR observations / raw detection" (Phase 00/03) | Legacy lọc reading dưới `minimum`/non-alnum **trước khi** row tồn tại (`ocr_router.py:216-217, 298-299`); detector raw map không rời khỏi PaddleReader (`paddle_engine.py:38`) | Không thể "preserve" thứ mà seam cũ không bao giờ phát hành | V2 adapter truy API rộng hơn của engine (detection trước lọc) **nếu public API cho phép**; nếu không, ghi `raw_access: "engine-filtered"` vào ModelCard và coi giới hạn là đã-tài-liệu — không giả vờ truy được (OUTPUT_PROVENANCE §việc-cần-làm) |
| X2 | "Prevent unauthorized downstream mutation" của verified text | `normalize_record` NFC vô điều kiện (`unicode_normalizer.py:15-28`); `clean_silver`+proofread rewrite `stage=="ocr"` rows (`text_correction.py:955-981, 1098-1202`) và strip provenance khi export (`text_correction.py:825-833, 1200-1202`) | Không thể chặn hoàn toàn mà không sửa module chuyển đổi (cấm bởi constraint) | Guard hook một điểm + content_hash detection (Phase 11 §5); NFC chấp nhận lossless-with-log; **cần DECISION_LOG approval** |
| X3 | "Preserve detector candidates, no silent drops" | `merge_regions` drop rows không before/after (`region_merge.py:39-78`); `image_reader` nuốt exception → drop toàn bộ rows (`image_reader.py:53-54`) | Legacy drop im lặng | V2 không dùng `merge_regions` trực tiếp (REFACTOR semantics vào evidence-logged arbitration, AUDIT §5); image_reader giữ nguyên (ngoài phạm vi) nhưng V2 adapter không raise — contract B4 đảm bảo không mất dấu ở tầng V2; loss từ image_reader swallow là legacy behavior, ghi nhận |
| X4 | SigLIP routing | `transformers` chưa cài [verified]; prototype SigLIP2 chỉ ở `search_silver.py` ngoài OCR scope | Cần dependency mới | Experimental, default OFF; approval deps riêng (rules 4.1); phương án không-dep: Ollama vision hint |
| X5 | TrOCR/PARSeq candidates | torch chỉ +cpu trong GPU venv; transformers chưa cài; VRAM 8 GB chia sẻ với paddle | Không chắc đồng hành được một tiến trình GPU | Chỉ sau benchmark riêng + approval hạ tầng (CUDA torch migration là quyết định riêng — Phase 07 §15) |
| X6 | "Existing image and PDF OCR interfaces" giữ nguyên | `pdf_reader._ocr_candidate` duck-type `pdf_image_retry` qua getattr (`pdf_reader.py:65`); bundled mode ép Tesseract-only (`pipeline.py:489-497`) | V2 phải tồn tại dưới đúng hình dạngduck-typed này | Compat adapter giữ cả ba method + hành vi error; bundled override cứng (B9) |
| X7 | Empty output ≠ failure/no-text (benchmark context) | Legacy sinh empty output khi filter(drop)/detect miss/không chữ — không phân biệt được (OUTPUT_PROVENANCE) | Mọi metric "empty-output rate" của V2 phải trung thực | V2 không tự phân loại empty là no_text; chỉ Phase 09 report + người xác minh GT (text_presence) mới kết luận |
| X8 | 0.85 min-confidence | Hardcode tại `pipeline.py:799` [verified AUDIT §10.8] | Config V2 phải round-trip checkpoint nhưng default phải = legacy | AeroConfig.min_confidence mặc định 0.85; exposure UI là quyết định sản phẩm riêng |
| X9 | Cancellation/timeout | Seam hiện tại không có intra-image cancellation; chỉ pause-file per record (`fill_silver.py:114,195`) | Yêu cầu Phase 10 cần cancel hook | Cancel nội bộ V2 tại stage boundaries; protocol progress bên ngoài giữ nguyên (B8) — không phát event mới lên stdout pipeline |

## Phần D — Benchmark & regression requirements (xuyên suốt)

1. **Gate cứng**: suite hiện hữu (215 tests tại 00b-3) xanh sau mọi thay đổi.
2. **Mọi tuyên bố số** đến từ `tools/bench_ocr.py` trên cùng corpus/config,
   một biến một lần (quy tắc A/B đã duyệt), artifacts `data/benchmarks/`
   (gitignore, không commit dữ liệu khách hàng).
3. **Baseline đối chiếu**: legs trong LEGACY_BASELINE.md §2 (chưa chạy — chờ
   phê duyệt); V2 A/B phải chạy sau khi baseline leg tồn tại, không so với số
   trí nhớ.
4. **GT**: accuracy chỉ tính khi GT người xác minh đạt chuẩn ANNOTATION_FORMAT
   (text_presence, protected_terms, validate sạch); CER/WER null khi ref rỗng;
   empty output không suy luận.
5. **Resource reporting**: giữ quy ước LEGACY_BASELINE §5 (mẫu RSS ≠ đỉnh tiến
   trình; GPU peaks chỉ từ tiến trình inference; nvidia-smi per-process [N/A]
   trên driver này).
6. **Regression lịch sử phải không tái diễn**: dictionary-regression
   (batch30 19→12), no_marks loss, denoise CAD erosion, CUÓN/CUỐN noise — mỗi
   cái là test case bắt buộc khi Phase 07/08 chạm đường tương ứng.

## Phần E — Trạng thái tài liệu

- MASTER_SPEC: hoàn chỉnh 12 phase (00–11) theo numbering bắt buộc.
- **Đã được duyệt kèm 7 amendments (18/12/2026)** — xem các khối
  "Amendment n (duyệt 18/12/2026)" ở Phase 00/01/04/05/06/09 và B.4, và
  DECISION_LOG C15–C21. Phase 00 = preparation (hoàn thành); Phase 01
  (Foundation tối thiểu + Image Intelligence) đang triển khai.
- Việc tiếp theo thuộc `PROGRESS.md` + `DECISION_LOG.md`.