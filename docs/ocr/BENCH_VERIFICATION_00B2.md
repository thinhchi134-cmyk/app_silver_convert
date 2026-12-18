# Phase 00B.2 — Xác minh harness benchmark OCR

Ngày xác minh: 18/12/2026 · Harness `00b-1` · Máy dev (Windows, `.venv-gpu`:
paddleocr 3.7.0, paddlepaddle-gpu 3.2.2, PyMuPDF 1.28.2, psutil, Pillow 10.2.0).
Mọi số liệu dưới đây là **đo thực** từ các run trong `data/benchmarks/`
(ngoài Git); không có số nào ước lượng hay bịa.

## 1. Preset `gui-default` có tái hiện cấu hình OCR của GUI cũ không?

Đối chiếu nguồn (không sửa gì):

| Hạng mục | Nguồn legacy | bench `gui-default` | Khớp |
|---|---|---|---|
| Chế độ OCR | `--ocr paddle` khi không bundled (pipeline.py:491) | `open_ocr("paddle", …)` | ✓ |
| Min confidence | 0.85 (CLI default ocr_router.py:29; literal pipeline.py:799) | default 0.85 | ✓ |
| Device | combo GUI phần tử đầu là CPU (input_page.py:87-90), GPU chỉ thêm khi có | default `cpu` | ✓ |
| Tesseract | `find_tesseract()` + kiểm tra `TesseractReader` (pipeline.py:150-159), `vie+eng` | `auto` + `vie+eng`; sanity run tự resolve được `C:\Program Files\Tesseract-OCR\tesseract.exe` | ✓ |
| Env flags | worker đặt `SILVER_HYBRID_OCR=1` luôn; `SILVER_OCR_REGIONS/ENSEMBLE/NO_MARKS=1` **nếu chưa đặt** (processing_worker.py:24-27) | đặt tường minh cả 4 theo preset (`environment.json` sanity-20: cả 4 = `"1"`) | ✓* |
| LLM diacritic | checkbox GUI mặc định tắt (`llm_diacritic=False`) | preset A `llm=False` | ✓ |
| Checkpoints | `PP-OCRv5_server_det` + `latin_PP-OCRv5_mobile_rec` (paddle_engine.py:4-5), `PP-OCRv5_server_rec` cho ensemble (ensemble.py:287), `PP-LCNet_x1_0_textline_ori` (phân loại hướng), VietOCR CPU (weights qua `SILVER_VIETOCR_WEIGHTS`), Tesseract `eng` cho hybrid | log run hiển thị đúng 4 model paddle được tạo/đọc | ✓ |
| Review passes (đường ảnh, min 0.85) | region pass (detect_blocks + enhance khối 1 dòng) → tile + retry_small (≤480px) + line_review/vertical_lines (≤1200px) + drawing enhance → vietnamese_retry (điều kiện `minimum ≤ .85` — thoa mãn) → content_review → word_review + reading_order → ensemble review → hybrid review → merge_regions → export `content_no_marks` | bench gọi đúng `ocr.image()` — toàn bộ chuỗi nằm trong seam đó, không mô phỏng lại | ✓ |
| EMF | chữ vector native, không OCR, bỏ lượt LLM (image_reader.py:56-58) | bench mirror đúng (5/20 mục sanity là EMF, 71 dòng `stage=emf_text`) | ✓ |

\* Khác biệt có chủ đích: GUI **tôn trọng** biến môi trường người dùng đã đặt;
bench **ghi đè** cả 4 để chạy tất định.

Khác biệt còn lại (tài liệu hóa, không phải khiếm khuyết cấu hình):

1. Production tiêu thụ OCR qua subprocess `silver_transfer` (engine JS) với cùng
   flags; bench gọi thẳng `open_ocr` — đúng seam tích hợp (audit §7). Các bước
   JS hậu kỳ (`split_image_ocr_results.mjs`, `export_clean_content`) không thuộc
   OCR nên ngoài phạm vi benchmark.
2. Chế độ bundled runtime (`SILVER_BUNDLED_RUNTIME=1` → chỉ Tesseract) không
   được mô phỏng; đây không phải mặc định GUI trên máy dev.
3. `image_reader` của production **nuốt** lỗi OCR (vẫn trả METADATA_ONLY);
   bench ghi `status=error` riêng — phục vụ yêu cầu (5), không làm sai lệch
   kết quả OCR của mục thành công.

**Kết luận T1: preset `gui-default` tái hiện cấu hình OCR của GUI cũ trên máy
dev** (mode, threshold, device, tesseract, cả 4 env flag, danh sách review
pass, checkpoints), qua đúng seam công khai.

## 2. Cold-start vs warm-inference

- `engine_init` (nạp model + ráp engine, tiến trình) ghi riêng trong
  `run_config.json` và `metrics.json`: sanity-20 = **18.46 s**. Không tính vào
  latency từng mục.
- Mục đầu tiên mỗi lần khởi động tiến trình được đánh `cold: true` trong
  `per_image.jsonl`; `metrics.json` có thêm `latency_warm_seconds` (loại mục cold).
- Sanity-20: overall mean/median/p95 = 4.802/3.036/11.42 s (n=20);
  warm = 4.454/2.494/26.132 s (n=19); mục cold = 11.42 s.
- Lưu ý: mục đầu còn bao gồm cả warm-up của lần suy luận đầu tiên; `engine_init`
  chỉ đo phần khởi tạo tiến trình.

## 3. Đo tài nguyên

- **RSS**: mẫu per-item qua psutil (psapi bị môi trường này chặn — lỗi 122,
  xem memory `psapi-blocked-use-psutil`). Sanity-20: 20 mẫu, cực đại mẫu
  `observed_max_rss_mb = 2429.3 MB`. `peak_rss_mb` (đỉnh OS) = `null` vì không
  đọc được — `memory_note` ghi rõ **cực đại mẫu ≠ đỉnh tiến trình**; không báo
  số mẫu như đỉnh thật.
- **GPU paddle**: `allocated/max_allocated/reserved/max_reserved`. Sanity-20:
  max_allocated **3325.7 MB**, max_reserved **5372.6 MB** (max_* là đỉnh do
  paddle ghi nhận; allocated/reserved là mẫu tại thời điểm gọi — trường
  `source` ghi rõ).
- **nvidia-smi per-process**: công cụ có mặt nhưng driver trên máy này trả
  `[N/A]` cho `used_memory` theo PID → `process_nvidia_smi_mb` không xuất hiện
  (hạn chế môi trường, harness không bịa số).

## 4. Correctness của metric — kiểm chứng bằng unit test

`tests/test_bench_ocr.py` (62 test trong file này; tổng suite **192/192 OK**):

- CER/WER giá trị biết trước (`cer("abcd","abxd")=0.25`, `wer` chèn/thay/xóa);
  ref rỗng → `None` (không phải 0); **dự đoán rỗng** → 1.0.
- Unicode tiếng Việt: NFD→NFC qua `normalize_text`; `fold_diacritics`
  (Đẳng cấp → dang cap); exact match phân biệt hoa/thường và dấu.
- Detection: IoU known-value, ghép tham lam không dùng trùng box, ngưỡng,
  loại box có tâm trong vùng `occluded`.
- Latency: p95 nearest-rank; cold/warm tách đúng.
- Resume: `load_completed` (mặc định tính lỗi, `--retry-errors` loại),
  `load_per_image` bản ghi sau thắng, chạy lại không nhân đôi mục.
- GT: đầy đủ luật validate, trùng key, sha256, `page`, polygon vượt khung ảnh.
- `select` tất định (linspace theo key sort; chạy lại cho manifest giống hệt),
  `scaffold` chặn bản nháp chưa gán nhãn, `--keys-file` lọc đúng + ghi
  `selection` (matched/of/missing) vào run_config.

## 5. Lỗi / engine bỏ qua / cảnh báo / suy giảm âm thầm — ghi riêng

| Loại sự kiện | Nơi ghi | Sanity-20 thực tế |
|---|---|---|
| Lỗi OCR từng mục | `errors.jsonl` (key, error, traceback) + `per_image.status=error` + failure rate | 0 lỗi / 20 |
| Output rỗng | `per_image.degradations: ["empty_output"]` | 6 mục (0.3 rate) |
| LLM bỏ qua/skip | `degradations: ["llm_skipped:native_emf"]`, `llm_error` (preset D) | chưa chạy preset D |
| PDF không có reader | `degradations: ["pdf_method_none:no_reader"]` | không chạy PDF |
| Cảnh báo trong lúc OCR | `per_image.warnings[]` (Python warnings, tối đa 50/mục) | 1 cảnh báo ở mục đầu (cold) |
| Cảnh báo/skip khi dựng engine (ensemble/hybrid bỏ qua…) | `run_config.engine_warnings` + `effective_features` | 1 ccache UserWarning; ensemble/hybrid/tesseract/regions **đều attach** |

## 6. Bảo toàn kết quả OCR thô + provenance

`raw_ocr.jsonl` lưu **original từng row** (không biến đổi): sanity-20 có 140
dòng — `provenance.stage` (ocr: 69, emf_text: 71), `model`
(`latin_PP-OCRv5_mobile_rec`: 59, `+ensemble`: 7, `tesseract/vie`: 3),
`confidence`, `bbox`, `coordinate_space`, `ensemble_candidates`,
`ensemble_flag`, `first_pass_text`. Unit test khẳng định round-trip JSON
nguyên vẹn — đủ dùng so V1 vs V2 sau này.

## 7. Sanity benchmark 20 ảnh tất định

- `select`: corpus **393 ảnh** (linspace trên key đã sort, all định), manifest
  kèm `sha256` + bytes từng ảnh: `data/benchmarks/sanity-20/manifest.json`
  (+ `manifest.keys.json`). *Lần đếm trước báo 389 — số thực theo bộ lọc đuôi
  của harness là 393 (manifest là căn cứ).*
- Run: `data/benchmarks/sanity-20/run` — preset gui-default, device gpu:
  **20/20 thành công**, 0 failure, 6 empty-output, 5 EMF native (71 dòng),
  latency ở §2. Full-corpus benchmark **không** tự khởi động (đúng ràng buộc).

## 8. Mẫu GT + hướng dẫn cho người xác minh

- `benchmarks/gt_template.jsonl` (validate sạch) + `docs/ocr/ANNOTATION_FORMAT.md`.
- Bổ sung §5: **quy trình scaffold** — `scaffold --run <run>` sinh
  `gt_draft.jsonl` (transcription trống + `ocr_draft` để đối chiếu nhanh);
  người gán nhãn bắt buộc xác minh từng dòng từ ảnh gốc, xóa `ocr_draft`, rồi
  mới `validate`.
- Đã sinh 10 bản nháp đầu: `data/benchmarks/sanity-20/run/gt_draft.jsonl`
  (còn 10 mục: chạy lại với `--limit 0`).

## 9. Test

- Suite đầy đủ: **192/192 OK** (`.venv-gpu -m unittest discover -s tests`).
- Test mới bắt được 1 bug tiềm ẩn có sẵn: `tesseract_override` là `Path`
  không serialize được → crash `run` khi truyền `--tesseract` (đã sửa,
  `resolve_tesseract` nhận cả str).

## Tệp đã thay đổi trong 00B.2

- `tools/bench_ocr.py` — engine_init timing, cold/warm latency, GPU
  reserved + nvidia-smi, nhãn RSS mẫu-vs-đỉnh, `degradations`,
  `engine_warnings`, thứ tự `environment.json` (sau build), `--keys-file`,
  lệnh `select` + `scaffold`, sửa `tesseract_override` serialization.
- `tests/test_bench_ocr.py` — +17 test (62 trong file).
- `docs/ocr/ANNOTATION_FORMAT.md` — §5 quy trình scaffold.
- `docs/ocr/BENCH_VERIFICATION_00B2.md` — tài liệu này.

## Hạn chế & blocker còn lại

1. **GT chưa có người gán nhãn** → toàn bộ accuracy còn `null` (đúng thiết
  kế). Việc cần làm: con người xác minh 10–20 bản nháp `gt_draft.jsonl`.
2. Đỉnh RSS tiến trình không đọc được trên máy này (psapi lỗi 122) → chỉ có
   cực đại mẫu; VRAM tiến trình qua nvidia-smi = `[N/A]` ở driver này.
3. Preset B/C/D chưa chạy benchmark (không tự động chạy full-corpus; D cần
   Ollama local + phê duyệt).
4. 6/20 ảnh empty-output (gồm `brotex.jpg` 3.1 MB, 26 s, 0 dòng) — cần người
   gán nhãn xác nhận ảnh thực sự không chữ (GT rỗng hợp pháp) hay là lỗ
   recall của OCR; đây là tín hiệu đầu tiên đáng chú ý cho OCR V2.
5. Corpus thực tế 393 ảnh (không phải 389 như đếm cũ).