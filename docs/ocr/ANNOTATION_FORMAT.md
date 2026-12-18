# Định dạng Ground Truth cho benchmark OCR (Phase 00B)

Tài liệu này mô tả định dạng ground truth (GT) cho `tools/bench_ocr.py`.
Mẫu placeholder: `benchmarks/gt_template.jsonl` (chỉ để tham khảo cấu trúc —
không phải GT thật, không chứa dữ liệu khách hàng).

## 1. Định dạng tệp

- Tệp **JSONL** (mỗi dòng một record JSON), UTF-8 (chấp nhận BOM).
- Tên tùy ý khi truyền qua `--gt`; khuyến nghị đặt **ngoài** thư mục mã nguồn
  (ví dụ `data/gt/...`) vì GT chứa nội dung tài liệu khách hàng — **không commit**.
- Kiểm tra cấu trúc: `python tools/bench_ocr.py validate --gt <file.jsonl> [--images-root <thư-mục-ảnh>]`

### Quy ước khóa (key)

Khóa GT phải trùng với khóa mục trong `per_image.jsonl` của run:

| Loại mục | Khóa | Ví dụ |
|---|---|---|
| Ảnh | đường dẫn **tương đối** so với thư mục nguồn, posix, viết thường (khóa không phân biệt hoa/thường) | `du-an-a/anh-001.jpg` |
| Trang PDF scan | `<đường dẫn tương đối.pdf>#<số trang>` — khai báo qua trường `page` | `du-an-c/ho-so.pdf#2` |

- `path` tương đối so với **thư mục nguồn** (`source`) của lệnh `run`.
- Nếu nguồn là một tệp ảnh đơn: `path` = tên tệp.
- Số trang PDF tính từ 1, theo thứ tự trang trong tệp.

## 2. Các trường của một record

### Bắt buộc

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `id` | string | Định danh duy nhất trong file GT (khuyến nghị: `TENBOFU-NNN`) |
| `path` | string | Đường dẫn tương đối posix so với thư mục nguồn |
| `transcription` **hoặc** `lines` | string / array | Nội dung đúng của ảnh/trang. `transcription` phải khác rỗng sau khi strip |

### Tuỳ chọn

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `page` | int ≥ 1 | Dành cho trang PDF; khóa tự thêm `#<page>` |
| `text_presence` | `"has_text"` \| `"no_text"` | **Do người xác minh** ảnh có chữ thật hay không. Bỏ trống = chưa xác minh (không được suy từ kết quả OCR). `"no_text"` cho phép `transcription: ""` |
| `sha256` | string hex 64 ký tự thường hoặc trống | Hash tệp ảnh để phát hiện ảnh đã thay đổi (dùng khi `validate --images-root`) |
| `lines[].text` | string | Nội dung từng dòng (thay cho `transcription` khi cần bounding box) |
| `lines[].order` | int ≥ 1 | Thứ tự đọc; không được trùng trong cùng record |
| `lines[].polygon` | array ≥ 3 điểm `[x, y]` | Vùng chữ gốc (pixel ảnh); bbox suy ra bằng min/max |
| `lines[].box` | `[x1, y1, x2, y2]` với `x1 < x2, y1 < y2` | Bounding box chữ nhật, thay thế polygon |
| `protected_terms` | array string | Thuật ngữ **không được sai** (tên riêng, mã số, đơn vị): đo recall riêng, so sau khi bỏ dấu |
| `difficulty` | array string | Gán nhãn khó (ví dụ `scan-mo`, `che-phu`, `bang-tay`) để phân tích lỗi theo nhóm |
| `occluded` | array `{polygon}` | Vùng bị che (tem, chữ ký, mờ): các GT box có tâm nằm trong vùng này **loại khỏi** chấm detection |
| `notes` | string | Ghi chú người gán nhãn (ảnh không chữ, nghi ngờ, ...) |

### Record GT hợp lệ tối thiểu

```json
{"id": "A-001", "path": "du-an-a/anh-001.jpg", "transcription": "CONG TY TNHH ACONS"}
```

### Record đầy đủ

```json
{"id": "B-014", "path": "du-an-b/ghi-chu-014.png",
 "lines": [{"text": "SƠ ĐỒ MẪU 1234", "order": 1, "polygon": [[10, 10], [300, 10], [300, 40], [10, 40]]},
           {"text": "NGÀY 01/02/2020", "order": 2, "box": [10, 50, 300, 80]}],
 "protected_terms": ["1234"], "difficulty": ["scan-mo"],
 "occluded": [{"polygon": [[0, 0], [60, 0], [60, 30], [0, 30]]}]}
```

### Trang PDF scan

```json
{"id": "C-003", "path": "du-an-c/ho-so.pdf", "page": 2, "transcription": "NỘI DUNG TRANG HAI"}
```

Chỉ trang **scan** (không có chữ nhúng) mới được benchmark — trang chữ nhúng
không qua OCR trong production.

## 3. Quy tắc validate (gương `validate_record` trong `tools/bench_ocr.py`)

Record bị loại khỏi chấm điểm (và báo issue) nếu:

1. Thiếu `id` hoặc `path`.
2. Không có `transcription` (string) và cũng không có `lines` (array).
3. `transcription` rỗng (chỉ khoảng trắng) và **không** có `text_presence: "no_text"` — dùng `lines`, hoặc khai báo `no_text` nếu đã xác minh ảnh không chữ.
4. `text_presence` có giá trị ngoài `has_text`/`no_text`; hoặc mâu thuẫn `no_text` với `transcription` khác rỗng.
5. `lines[i]` không có `text` khác rỗng; `order` trùng hoặc < 1; `polygon` < 3 điểm; `box` sai 4 số hoặc x1 ≥ x2 / y1 ≥ y2.
6. `sha256` có giá trị nhưng không phải hex 64 ký tự thường.
7. `page` có giá trị nhưng không phải int ≥ 1.
8. `difficulty` / `protected_terms` / `occluded` sai kiểu.
9. Trùng khóa GT trong file (bản ghi sau bị loại, báo issue).

Khi `--images-root` được truyền, `validate` còn kiểm tra: tệp tồn tại, `sha256`
khớp, polygon không vượt khung ảnh (cần PIL đọc được ảnh).

## 4. Ngữ nghĩa chấm điểm

- So sánh sau **NFC + gộp khoảng trắng** (`normalize_text`).
- **CER có dấu**: khoảng cách Levenshtein ký tự / độ dài ref.
- **CER không dấu**: cùng công thức sau `fold_diacritics` (bỏ dấu kết hợp, đ→d, thường).
- **WER**: khoảng cách chỉnh sửa trên token cách nhau bởi khoảng trắng / số token ref.
- **Exact match**: `normalize_text(ref) == normalize_text(hyp)`.
- **Detection P/R**: ghép tham lam theo IoU giảm dần, ngưỡng mặc định 0.5
  (`--iou-threshold`); bbox dự đoán lấy từ row có `provenance.stage == "ocr"`.
- **Corpus metric**: micro-average (tổng khoảng cách / tổng độ dài); kèm
  per-image mean trong `metrics.json`.
- **Có chữ / không chữ (text presence)**: prediction = OCR trả ≥ 1 dòng cho mục
  đó. **Chỉ** mục có `text_presence` do người xác minh mới vào ma trận
  TP/FP/FN/TN; precision/recall/F1, `false_positive_rate_on_no_text` (ảnh không
  chữ nhưng OCR "bịa" chữ), `empty_output_rate_on_has_text` (ảnh có chữ thật
  nhưng OCR trả rỗng). Mục chưa gán nhãn đếm riêng vào `unverified_items`,
  mục GT không có kết quả chạy đếm vào `no_result_items` — không bao giờ suy
  đoán nhãn từ kết quả OCR.

### Không bao giờ bịa số

- **Ref rỗng** (GT không có chữ) → CER/WER là `null` cho mục đó, **không phải 0**.
- **Không có GT** → toàn bộ khối accuracy `null` kèm `reason`.
- Mục GT không có kết quả trong run (chưa chạy / bị `--limit` cắt) → đếm
  `gt_without_result`, không tính vào metric.
- Mục OCR lỗi (`status == "error"`) → tính vào failure rate, không tính vào
  latency (chỉ mục thành công) và không tham gia accuracy.

## 5. Gán nhãn

- Gán nhãn thủ công (người thật đọc ảnh và chép lại); không dùng output OCR
  làm GT (tránh vòng lặp tự xác nhận).
- Chép **nguyên văn** kể cả lỗi chính tả của tài liệu gốc; không chuẩn hóa
  hoa/thường hay dấu — harness tự chuẩn hóa khi so.
- Ảnh đã xác minh **không có chữ thật**: `"transcription": ""` +
  `"text_presence": "no_text"`. Không được suy luận "ảnh không chữ" chỉ vì OCR
  trả 0 dòng — empty output có thể là lỗi OCR (xem `docs/ocr/OUTPUT_PROVENANCE.md`).
- Ghi `protected_terms` cho các chuỗi phải chính xác tuyệt đối (mã số, tên
  riêng, ngày tháng, số liệu).
- Sau khi gán nhãn, chạy `validate --gt ... --images-root ...` và chỉ dùng
  khi không còn issue.

### Qui trình scaffold (bản nháp hỗ trợ đối chiếu)

1. `python tools/bench_ocr.py scaffold --run <thư-mục-run> [--limit N]`
   → `<thư-mục-run>/gt_draft.jsonl`: mỗi record có `transcription` để **trống**,
   `ocr_draft` (array nội dung OCR của mục đó, chỉ để đối chiếu) và `priority`.
   Mục **OCR trả 0 dòng được đưa lên ĐẦU file** với `priority: "empty_output"`
   — phải xác minh thủ công từng mục này (ảnh có chữ thật hay không?).
2. Người gán nhãn mở **ảnh gốc**, đối chiếu với `ocr_draft`, rồi tự gõ nội dung
   đúng vào `transcription` (sửa lỗi OCR, bù chữ thiếu). Không copy nguyên
   `ocr_draft` khi chưa xác minh từng dòng — `ocr_draft` chỉ là điểm khởi đầu
   cho việc đối chiếu, không phải ground truth.
3. Với record có bounding box cần chấm detection: thêm `lines[].box`/`polygon`
   theo ảnh gốc; vùng bị che khác khai báo vào `occluded`.
4. Xác minh **có chữ / không chữ** cho mọi ảnh trong phạm vi GT: điền
   `text_presence` = `"has_text"` (có chép `transcription`) hoặc `"no_text"`
   (đã chắc chắn ảnh không chứa chữ thật — khi đó `transcription: ""` hợp lệ).
5. Xóa trường `ocr_draft` và `priority` sau khi hoàn tất, rồi chạy
   `validate --gt ... --images-root ...`. Trước bước này validator sẽ cố ý báo
   "'transcription' rỗng" cho mỗi bản nháp chưa gán nhãn xong.