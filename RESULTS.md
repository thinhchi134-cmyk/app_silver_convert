# Danh mục Results

App và runner Python mặc định ghi kết quả vào `data/output/silver-batches-<giờ-chạy>/`. Nếu chọn nơi lưu khác, tìm `job_location.json` trong thư mục lần chạy để mở hồ sơ job và log.

| Đường dẫn | Dùng để làm gì |
|---|---|
| `job_location.json` | Chỉ đến `data/jobs/<job-id>/` và `data/logs/<job-id>.log`. |
| `templates/manifest.json` và các template JSONL | Xem dự án, nhóm, thời điểm upload, nguồn của thời điểm và danh sách phiên bản trong mỗi chunk. |
| `<project>/<nhóm>_<giờ>/chunk-001/silver_base.jsonl` | Xem kết quả bước đọc nguồn ban đầu. |
| `<project>/<nhóm>_<giờ>/chunk-001/silver_filled.jsonl` | Xem bản ghi sau khi ghép kết quả chuyển đổi, phục hồi và mô tả AI nếu có. |
| `chunk-001/converted/` | Kết quả chuyển đổi, đoạn chữ, DXF và ảnh xem trước nếu có. |
| `chunk-001/exotic/` | Chữ và metadata phục hồi, bản xem trước, danh mục hoặc tệp con của archive nếu có. |
| `chunk-001/unsupported/` | Thông tin về các tệp cần bộ đọc hoặc bước chuyển đổi khác. |
| `chunk-001/handoff/` | `QUALITY_REPORT.md`, thống kê kiểm tra, danh sách lỗi, metadata đặc thù và `tables/` chứa Parquet nếu có. |
| `chunk-001/search/` | `search.sqlite`, cấu hình và thống kê tìm kiếm từ khóa. |
| `chunk-001/vlm_usage.json` | Số lượt gọi Ollama, token, cache và kết quả AI của lô nếu đã chạy bước này. |
| `<project>/<loại>_<giờ>/*_silverfill.jsonl` | Bản xuất JSONL theo dự án và loại để đối chiếu. |
| `upload_ready/<project>_<loại>/<project>_chunkN_YYYYMMDD_HHmmss.jsonl` | JSONL sẵn sàng bàn giao. [Quy tắc xuất](UPLOAD_READY.md) |
| `interrupted/` | Kết quả dở được giữ lại khi runner chạy lại một lô bị gián đoạn. |

### Hồ sơ và dữ liệu phục vụ chạy

- `data/jobs/<job-id>/input.jsonl` lưu danh sách đầu vào. `checkpoint.json` lưu cấu hình, trạng thái và danh sách lô đã hoàn tất.
- `data/jobs/<job-id>/output.jsonl` tổng hợp bản ghi từ các lô đã lưu. `errors.jsonl` cung cấp dữ liệu cho bảng **Tệp chưa xử lý được** trên trang Xuất kết quả.
- `data/logs/` giữ nhật ký. `data/temp/` chứa tệp làm việc tạm. `data/cache/` giữ cache PaddleX theo cấu hình mặc định và kết quả mô tả Ollama.

Xem `handoff/QUALITY_REPORT.md` để kiểm tra từng lô. Khi bàn giao, dùng bộ JSONL trong `upload_ready/`. Thư mục `outputs/` có thể chứa kết quả từ script PowerShell cũ.
