# Các tầng output của OCR legacy — tầng nào quan sát được?

Phase 00B.3. Tài liệu này ghi rõ **từng tầng output** của đường OCR legacy và
tầng nào harness (`tools/bench_ocr.py`) đo được, để không ai hiểu nhầm
`raw_ocr.jsonl` là "output thô của detector/recognition".

## Bức tranh 5 tầng

| # | Tầng | Nội dung | Quan sát được? | Bằng chứng |
|---|---|---|---|---|
| 1 | **Raw detection** | Box văn bản PaddleOCR detector trả ra, trước khi recognize | **Không** | `PaddleReader.__init__` (`core/ocr/paddle_engine.py:38`) cấu hình PaddleOCR nội bộ; detector output không bao giờ rời khỏi reader |
| 2 | **Raw recognition** | Toàn bộ reading (text + confidence) từng lần recognize, kể cả reading bị loại | **Không** | Reading chỉ tạo row khi `confidence >= minimum` **và** có ký tự alnum, lọc tại `core/ocr/ocr_router.py:216-217` (đường ảnh) và `:298-299` (đường chunks/PDF) — reading bị loại **không để lại dấu vết nào** trong output |
| 3 | **Intermediate review** | Row sau từng review pass (ensemble, hybrid, word_review, retry) | **Một phần, per-row** | Row giữ `provenance` với `first_pass_text` (`ocr_router.py:324`), model, confidence, bbox, và các trường trước/sau của pass sửa (xem `docs/ocr/LEGACY_OCR_AUDIT.md`). **Row bị các pass này loại cũng không để lại dấu vết** |
| 4 | **Legacy OCR API output** | Danh sách row cuối cùng trả về từ `ocr.image()` / `ocr.pdf_page()` / `ocr.pdf_image_retry()` | **Có — đây là tầng harness ghi** | `raw_ocr.jsonl` trong mỗi run = đúng output của seam công khai `open_ocr()` (`core/ocr/ocr_router.py:85`) |
| 5 | **Final conversion output** | Nội dung sau khi pipeline production xử lý tiếp (fill_silver, split_chunks, export_clean_content, text-quality...) | **Không thuộc phạm vi bench** | Harness chỉ gọi tới tầng 4; tầng 5 thuộc về đánh giá chuyển đổi tài liệu, không phải OCR |

## Hệ quả trực tiếp cho benchmark

1. **`raw_ocr.jsonl` KHÔNG phải raw detection/recognition.** Nó là output đã qua
   toàn bộ review pass của Legacy OCR API (tầng 4). Mọi metric từ harness đều là
   metric của *hệ thống OCR legacy hoàn chỉnh*, không phải của từng model con.

2. **Empty output không suy luận được nguyên nhân.** Khi một mục trả 0 dòng, seam
   công khai không phân biệt được ba trường hợp:
   - không phát hiện được box nào (lỗi tầng 1);
   - có phát hiện nhưng confidence < `minimum` hoặc không alnum (lọc tầng 2);
   - có phát hiện nhưng mọi row bị review pass loại (tầng 3).

   Muốn phân biệt phải đo ở tầng 1–3, tức là **sửa code OCR** — ngoài phạm vi
   Phase 00B (harness chỉ quan sát). Lệnh `investigate` chỉ thu thập bằng chứng
   gián tiếp (kích thước, định dạng, latency, cấu hình engine) và yêu cầu người
   xác minh ảnh gốc; không bao giờ kết luận thay người.

3. **Một ngoại lệ một phần của tầng 2**: khi bật `regions` và preset ≤ 0.85,
   reading confidence ∈ [0.6, minimum) khớp mẫu PRICE được gom vào danh sách
   `rejected` nội bộ và đưa vào `vietnamese_retry.review()`
   (`ocr_router.py:255-257, 342-345`) — nhưng chỉ khi chúng **được nhận lại** mới
   xuất hiện ở tầng 4. Reading bị loại lần cuối vẫn không để lại dấu vết.

4. **EMF native text là ngoại lệ vui**: row có `provenance.stage == "emf_text"`
   không qua nhận dạng raster; chúng tách khỏi OCR raster trong báo cáo latency
   (`item_category` trong harness).

## Quy ước đặt tên trong artifact

| Artifact | Tầng thực chất |
|---|---|
| `raw_ocr.jsonl` | Tầng 4 — Legacy OCR API output (Đã qua review pass) |
| `per_image.jsonl` | metadata tầng 4: số dòng, latency, warnings, degradations |
| `metrics.json` | tổng hợp từ tầng 4 (+ GT người xác minh nếu có) |
| `empty_output_analysis.json` | bằng chứng quan sát được cho mục empty (tầng 4 trở về trước: không truy được) |

## Việc cần làm nếu sau này cần tầng 1–3

Nếu tương lai cần đo raw detection/recognition (ví dụ để so V1 vs V2 ở tầng
model), phải thêm **hook quan sát** vào `PaddleReader`/`OCR.chunks` — không được
suy ngược từ tầng 4. Đây là thay đổi code OCR, cần phê duyệt riêng.