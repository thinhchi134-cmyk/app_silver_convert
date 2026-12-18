# AERO OCR V2 — Kiến trúc hệ thống (Architecture)

Trạng thái: ĐỀ XUẤT — chờ phê duyệt (xem `DECISION_LOG.md`). Tài liệu mô tả
kiến trúc đích; chưa có code V2 nào được viết. Mọi claim về hệ thống hiện hữu
đều đối chiếu `docs/ocr/LEGACY_OCR_AUDIT.md` (gọi tắt: AUDIT) với đánh số
`file:line` tại thời điểm audit (branch `feature/ocr-v2`, HEAD `1aab7e4`).

## 1. System context

OCR V2 (AERO — Adaptive Evidence-driven Recognition and OCR) là **subsystem
độc lập** nằm sau cùng các seam công khai mà hệ chuyển đổi tệp đang dùng. Hệ
chuyển đổi, chunking, export, UI không biết V2 tồn tại.

```mermaid
flowchart LR
    subgraph APP["Ứng dụng chuyển đổi (không đổi)"]
        UI[PySide6 UI / processing_worker]
        PIPE[core/processing/pipeline.py]
        FS[pipeline/silver_transfer/fill_silver.py]
    end
    subgraph SEAMS["Seam công khai — hợp đồng bất biến (AUDIT §7)"]
        OO["open_ocr(mode, minimum, device, ...)"]
        IMG["ocr.image(path)"]
        PDF["ocr.pdf_page(page)"]
        PIR["ocr.pdf_image_retry(page)"]
    end
    subgraph ADAPT["core/aero/compat — lớp tương thích (MỚI, cô lập)"]
        AD[LegacyCompatAdapter<br/>config object + feature flags + fallback]
    end
    subgraph V2["core/aero/ — AERO V2 (MỚI, cô lập)"]
        CTRL[GlobalController]
        STAGES[Stages: profile → detect → arbitrate →<br/>reconstruct → preprocess → recognize →<br/>verify → recover → layout → finalize]
        POOL[Model adapter pool<br/>det / rec / verifier / LLM]
        EV[EvidenceStore — bất biến]
    end
    subgraph LEGACY["Legacy OCR (giữ nguyên, fallback)"]
        L1[core/ocr/ocr_router.py open_ocr]
        L2[core/ocr/* engines + review passes]
    end
    UI --> PIPE --> FS --> SEAMS
    SEAMS --> AD --> CTRL --> STAGES --> POOL
    STAGES --> EV
    AD -. "fallback: engine lỗi/thiếu/<br/>cờ tắt/bundled runtime" .-> L1 --> L2
```

Quy tắc sở hữu:

- `core/aero/` **không import** vào `core/ocr/` theo chiều ngược lại; legacy không biết V2.
- Legacy được reuse **chỉ qua adapter** có chủ đích (bảng reuse: AUDIT §5 —
  KEEP/WRAP/REFACTOR), không gọi các hàm review pass của legacy trực tiếp từ V2.
- Bundled runtime (`SILVER_BUNDLED_RUNTIME=1`, Tesseract-only — AUDIT §1) luôn
  đi đường legacy; V2 không xuất hiện trong tiến trình bundle.

## 2. Runtime processing flow (đường ảnh, chế độ V2 bật)

```mermaid
sequenceDiagram
    participant IR as image_reader (không đổi)
    participant AC as CompatAdapter
    participant C as Controller
    participant E as EvidenceStore
    participant P as Model pool

    IR->>AC: ocr.image(path)
    AC->>AC: resolve config (flags, preset, budgets)
    alt V2 disabled / engine thiếu / bundled
        AC->>AC: gọi open_ocr legacy (hành vi cũ 100%)
    end
    AC->>C: run(path, config)
    C->>E: mở ImageEvidence (sha256, kích thước, EXIF)
    C->>C: S1 profile (chất lượng, kích thước, dự đoán text-presence)
    C->>C: S2 chọn execution level (fast | adaptive | deep) + plan
    C->>P: detect (primary; secondary/residual nếu budget cho phép)
    P-->>C: detector candidates (chưa lọc, có model id)
    C->>E: ghi candidates + rationale
    C->>C: S3-S5 arbitrate → reconstruct → preprocess variants
    C->>P: recognize (routing theo loại vùng:vie/eng/kỹ thuật)
    P-->>C: recognition candidates + calibrated scores
    C->>C: S6 verify (presence, garbage, lexical/semantic, protected tokens)
    opt còn thiếu chữ & budget còn
        C->>P: S7 recovery (local redetect, gap analysis, contextual)
    end
    C->>C: S8 layout + reading order + arbitration cuối
    C->>E: đóng evidence pack (hash, version, budgets)
    C-->>AC: rows (schema legacy tương thích + provenance V2)
    AC-->>IR: list[Row]
```

Đường PDF (`pdf_page` / `pdf_image_retry`): render trang → cùng pipeline ảnh,
khác ở lớp coordinate-space (`pdf_pixels_216dpi`), chất lượng render và gate
fallback của `pdf_reader._ocr_candidate` (giữ nguyên — AUDIT §2.2).

## 3. Component dependency diagram (phạm vi `core/aero/` — ĐỀ XUẤT)

```mermaid
flowchart TD
    subgraph compat["compat/ (duy nhất thấy seam)"]
        A1[LegacyCompatAdapter]
        A2[RowMapper<br/>V2 evidence → row schema cũ]
        A3[ConfigResolver<br/>flag/env → AeroConfig object]
    end
    subgraph core["aero/ lõi"]
        C1[controller.py<br/>state machine + budgets]
        C2[evidence.py<br/>EvidenceStore bất biến]
        C3[stages/ … một module mỗi phase 01–10]
        C4[arbitration/ … IoU, grouping, reconstruction]
        C5[budgets.py<br/>RetryBudget, TimeBudget]
    end
    subgraph adapters["adapters/ (model isolation)"]
        D1[det/: paddle_ppocr, craft, dbnet++]
        D2[rec/: paddle_rec, vietocr, tesseract, trocr*, parseq*]
        D3[verify/: presence, garbage, lexical, semantic, llm]
        D4[llm/: ollama client (wrap core/ai gates)]
    end
    subgraph reuse["reuse/ (adapter tới legacy — AUDIT §5)"]
        R1[correction_rules guards]
        R2[ocr_diacritic gates]
        R3[deskew, enhance_region, emf_text]
        R4[regions.detect_blocks, region_merge semantics]
    end
    A1 --> C1
    A2 --> C2
    C1 --> C3 & C4 & C5
    C3 --> adapters & reuse
    adapters -. "KHÔNG import ngược từ legacy trừ reuse/" .-> reuse
```

Ràng buộc phụ thuộc:

- `adapters/` chỉ giao tiếp qua interface (`ModelAdapter` protocol — Phase 00);
  không module adapter nào được mutate kết quả OCR cuối — chúng trả **candidates**.
- `reuse/` là nơi DUY NHẤT được import `core/ocr/*` và `core/processing/correction_rules`;
  mỗi wrapper ghi rõ phase sở hữu và test hợp đồng riêng.
- `core/aero/` không import `app/`, `pipeline/`, `fill_silver`; config đi vào
  qua `ConfigResolver` (khắc phục D8 — env-var biến thành config object tường minh).
- Package mới, cô lập: vi phạm nào cũng là lỗi review (xem `DEVELOPMENT_RULES.md`).

## 4. Controller state transitions

State machine tường minh (khắc phục D5 god-method). Mỗi transition ghi
`{stage, decided, evidence_ref, latency_ms, budget_spent}` vào evidence pack.

```mermaid
stateDiagram-v2
    [*] --> INIT: nhận ảnh + config
    INIT --> PROFILED: S1 image intelligence
    PROFILED --> PLANNED: chọn execution level + plan
    PLANNED --> DETECTED: detect (primary [+secondary/residual])
    DETECTED --> ARBITRATED: S4 detection arbitration
    ARBITRATED --> RECONSTRUCTED: S5 text region reconstruction
    RECONSTRUCTED --> RECOGNIZED: S6 preprocess + S7 recognize
    RECOGNIZED --> VERIFIED: S8 verify + candidate ranking
    VERIFIED --> RECOVERING: còn missing-text signal & budget
    VERIFIED --> LAYOUTED: không còn việc recovery
    RECOVERING --> LAYOUTED: recovery xong/hết budget
    LAYOUTED --> FINALIZED: reading order, grouping, arbitration cuối
    FINALIZED --> [*]: rows + evidence pack
    DETECTED --> DEGRADED: detector lỗi (mọi adapter)
    RECOGNIZED --> DEGRADED: rec engine lỗi toàn bộ
    DEGRADED --> LEGACY_HANDOFF: adapter trả legacy fallback
    LEGACY_HANDOFF --> [*]
    PLANNED --> ABORTED: cancel/timeout
    RECOVERING --> ABORTED: cancel/timeout
    ABORTED --> [*]
```

Bất biến của controller:

- Controller là **quyết định cuối cùng**; review pass độc lập không được ghi đè
  text đã `VERIFIED` (khắc phục D13 — chuỗi edit chấp nhận từng bước nhưng drift).
- Mọi lần vào `RECOVERING`/`DEGRADED` phải có **bằng chứng** (quality,
  uncertainty, missing-text) — không escalation theo lịch.
- `RetryBudget` toàn cục + budget từng stage (khắc phục D11): hết budget →
  chuyển trạng thái tiếp theo, ghi lý do; không vòng lặp vô hạn.
- Cancel/timeout kiểm tra tại ranh giới stage (seam hiện tại không có — AUDIT §7).

## 5. Ba execution level

| Level | Khi nào vào | Stage chạy | Đặc trưng |
|---|---|---|---|
| **Fast** | Ảnh sạch: profile điểm chất lượng cao, dự đoán text-presence cao, kích thước/tỷ lệ trong vùng quen thuộc | profile → detect(primary) → recognize → verify tối thiểu → layout | 1 detector, 1 rec engine; không LLM; mục tiêu ≤ latency legacy tiles-only |
| **Adaptive** | Tín hiệu trung tính: mờ/nhiễu nhẹ, chữ nhỏ, ảnh rất lớn/cực lớn, mixed-language, bảng dense | full pipeline S1–S8, multi-scale tiling, secondary detector có mục tiêu, rec routing, verify đầy đủ | Đây là mặc định cho corpus tài liệu pha trộn |
| **Deep recovery** | Bằng chứng thiếu chữ sau verify: gap không khớp dòng, area dự đoán có chữ mà detect miss, confidence phân bố bất thường, ký protection-token không tìm thấy | adaptive + redetection cục bộ, preprocessing variant sinh thêm, multi-engine agreement, LLM verification có gate | Budget riêng, cap cứng; kết quả recovery luôn nhãn `inferred`/`review_required`, không bao giờ `observed` |

Escalation một chiều trong một lần chạy (fast → adaptive → deep), không tự
tụt level; level cao hơn chỉ vào khi bằng chứng yêu cầu (quy tắc chống
overprocessing — đối lập với legacy vốn chạy mọi pass cho mọi ảnh).

## 6. Integration boundaries (hợp đồng giữ nguyên — AUDIT §7)

| # | Boundary | Hợp đồng | Ai chịu trách nhiệm tương thích |
|---|---|---|---|
| B1 | `open_ocr(mode, minimum, device, *, tesseract_path, tesseract_languages, ensemble, regions, no_marks)` — `ocr_router.py:85` | Chữ ký không đổi khi V2 được bật qua cờ; V2 nhận config object bên trong adapter | `compat/LegacyCompatAdapter` |
| B2 | `ocr.image(path) -> list[Row]` — `image_reader.py:52` | Row schema §2.3 AUDIT: `page_number`, `section_title`, `content`, `provenance{stage:"ocr", model, confidence, bbox, coordinate_space, ...}`; lỗi không được escape dưới dạng exception không xử lý | `compat/RowMapper` |
| B3 | `ocr.pdf_page(page)` / `ocr.pdf_image_retry(page)` — `pdf_reader.py:65-67` (duck-typed) | Cùng contract row; coordinate space `pdf_pixels_216dpi`; `pdf_reader._ocr_candidate` quyết định candidate nào giữ — V2 chỉ cung cấp | `compat` + giữ nguyên pdf_reader |
| B4 | Status/error: tổng lỗi → `([], None, detail chứa "OCR failed: <Type>", "METADATA_ONLY", False)`; một phần → `"PARTIAL"` — `image_reader.py:50-70` | Adapter bắt mọi lỗi V2, map về đúng shape này | `compat` |
| B5 | Chuỗi coupling `"No OCR text passed the confidence filter."` trong detail — `split_image_ocr_results.mjs` filter theo chuỗi này | V2 phải phát hành đúng chuỗi đó khi empty-by-filter (hoặc cùng lúc sửa .mjs — KHÔNG tự ý) | `compat/RowMapper` |
| B6 | `content_no_marks` khi `no_marks` | RowMapper sinh field tương tự | `compat/RowMapper` |
| B7 | `checkpoint.json` settings round-trip + resume equality — `pipeline.py:198-200` | Config V2 serialize được, deterministic | `compat/ConfigResolver` |
| B8 | `SILVER_PROGRESS=1` protocol (`file_start/file_done/writing/record_written`) + pause-file per record | V2 không phát progress event mới lên stdout của pipeline; cancellation hook nội bộ chỉ | `compat` |
| B9 | Bundled runtime Tesseract-only — `pipeline.py:488-495` | `SILVER_BUNDLED_RUNTIME=1` → adapter không bao giờ chọn V2 | `compat/ConfigResolver` |

**Rủi ro downstream mutation** (khắc phục yêu cầu "prevent unauthorized
mutation"): các stage sau OCR trong pipeline có thể viết lại text
(`text_correction._context_repair`, agents `spell`, `vlm_reader` corrections —
AUDIT D13). Cơ chế đề xuất (Phase 00/11, chi tiết trong MASTER_SPEC):

1. Row V2 đã verify mang `provenance.aero.state = "verified"` + hash nội dung.
2. Adapter downstream hiện được phép sửa được phát hiện qua đối chiếu hash:
   sửa mà không đổi hash → stage đó phải ghi `provenance.downstream_edit`
   (bắt buộc nếu muốn sửa); wrapper guard đặt ở seam `fill_silver` (một điểm,
   không đụng module chuyển đổi khác).
3. Không redesign các module này — chỉ thêm điều kiện ghi provenance khi chúng
   đã chọn sửa (hành vi sửa giữ nguyên cho legacy).

## 7. Mô tả bằng văn bản của các sơ đồ (phòng khi renderer không chạy mermaid)

- **Context**: UI → pipeline → fill_silver → 4 seam → CompatAdapter → (V2 | legacy fallback).
- **Flow ảnh**: image → adapter → controller → 10 stage có budget → RowMapper → rows.
- **Dependency**: compat → controller → stages/arbitration/budgets → adapters/reuse;
  một chiều, không vòng (khắc phục D15).
- **State machine**: INIT → PROFILED → PLANNED → DETECTED → ARBITRATED →
  RECONSTRUCTED → RECOGNIZED → VERIFIED → (RECOVERING) → LAYOUTED → FINALIZED;
  nhánh DEGRADED → LEGACY_HANDOFF; nhánh ABORTED cho cancel/timeout.
- **Ba level**: fast/adaptive/deep như §5, escalation một chiều có bằng chứng.
- **Boundaries**: 9 contract B1–B9 như §6.