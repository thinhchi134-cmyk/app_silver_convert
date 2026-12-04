# Cấu trúc upload_ready

```text
upload_ready/
├── p132xx-cocobay-ocean-resort_anh_ocr/
│   └── p132xx-cocobay-ocean-resort_chunk1_20261130_083155.jsonl
├── p132xx-cocobay-ocean-resort_anh_khong_ocr/
│   └── p132xx-cocobay-ocean-resort_chunk1_20261130_083155.jsonl
└── p132xx-cocobay-ocean-resort_pdf/
    ├── p132xx-cocobay-ocean-resort_chunk1_20261130_083155.jsonl
    └── p132xx-cocobay-ocean-resort_chunk2_20261130_083155.jsonl
```

Thư mục có dạng `<dự-án>_<loại-file-xử-lý>`. Tên JSONL có dạng `<dự-án>_chunk<số>_YYYYMMDD_HHmmss.jsonl` với thời điểm tải lên theo UTC+7. Phần tên dự án dùng dấu gạch ngang. Hậu tố hash của nhóm Inbox được bỏ khi xuất và pipeline kiểm tra tên bị trùng. Mỗi loại và thời điểm có dãy chunk riêng bắt đầu từ 1, tối đa **5.000 record mỗi JSONL**. Một dòng tương ứng một phiên bản tài liệu.

| Nhóm | Nội dung |
|---|---|
| `anh_ocr` | Ảnh có ít nhất một đoạn chữ OCR đạt bộ lọc. |
| `anh_khong_ocr` | OCR đã chạy và chưa thu được chữ đạt ngưỡng. Bản ghi vẫn có thể có mô tả Ollama với nguồn `vlm`. |
| `anh_ocr_can_kiem_tra` | Kết quả OCR cần kiểm tra, gồm lỗi hoặc trường hợp chưa xác nhận. |
| `pdf`, `csv`, `excel`, `db`, `dwg`, `svg` và các nhóm khác | Kết quả trích xuất theo định dạng. |

Mỗi bản ghi giữ ID, `content_hash`, `file_name` và `file_path` từ template. Văn bản trích xuất thông thường được chia tối đa 1.000 ký tự mỗi chunk. Chunk PDF giữ số trang. CSV và Excel có thể được bổ sung dữ liệu Parquet ở bước xuất. SQLite đưa dữ liệu các bảng thường trực tiếp vào `chunks`. Bản xem trước, DXF và Parquet nằm trong thư mục kết quả từng lô.

Runner xuất thư mục này sau khi hoàn tất các lô. Một bản ghi `METADATA_ONLY` có thể đã tạo được tệp dẫn xuất, ví dụ DWG đã chuyển sang DXF nhưng chưa tìm thấy chữ để trích xuất. Xem `detail`, `derived_extraction` và [báo cáo kết quả](RESULTS.md) khi cần đối chiếu.
