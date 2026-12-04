# Tích hợp AI

## Mô tả ảnh cục bộ bằng Ollama

Silver gửi vai trò **trợ lý kiểm tra OCR và lập chỉ mục hình ảnh cho một công ty xây dựng** trong message `system`. Phạm vi gồm ảnh công trường, văn phòng, sự kiện, vật tư, tài liệu và ảnh màn hình. Model ưu tiên chi tiết nhìn thấy giúp tìm lại đúng ảnh. Thay đổi prompt, vai trò hoặc schema tạo khóa cache mới.

Trong app, vào **Đầu vào → AI mô tả ảnh**. Để trống model để dùng mặc định `qwen3.5:4b` hoặc nhập tên model vision đã tải vào Ollama. Runner kết nối `127.0.0.1:11434`.

```powershell
ollama pull qwen3.5:4b
```

Silver xét ảnh chưa có nội dung và ảnh có cụm OCR để đối chiếu. Với ảnh có OCR, Ollama xem ảnh và tối đa 8 cụm chữ trong cùng một lượt gọi, đánh giá chữ có đủ ngữ cảnh tìm kiếm và đề xuất sửa lỗi nếu đọc rõ. Bản OCR gốc được giữ. Mô tả bổ sung và cụm hiệu đính có provenance `vlm` riêng.

Ở **Phạm vi AI**, chọn **Thử tối đa 30 lượt** hoặc **Tất cả ảnh đủ điều kiện**. Ollama xử lý tuần tự, giữ model giữa các ảnh trong lô rồi yêu cầu giải phóng sau lô. Kết quả được lập chỉ mục và xuất vào `upload_ready`. Mỗi lô đã hoàn thành bước AI có `vlm_usage.json`.

Kết quả AI được lưu theo từng ảnh trong `data/cache/vlm`. Nếu kết nối Ollama bị gián đoạn, mở lại Ollama rồi dùng **Tiếp tục job** với cùng model và phạm vi. Lô dở được đọc lại và dùng cache của các ảnh đã xử lý khi ảnh, model và prompt khớp.

Runner kiểm tra Ollama và khả năng nhận ảnh của model trước khi bắt đầu. Trang **Xử lý** hiện số ảnh đủ điều kiện đã xét trong lô, số mô tả, cache, lỗi và ảnh model trả về không rõ. Khi bấm **Tạm dừng sau lô**, Silver đợi bước Ollama của lô hiện tại hoàn tất trước khi ghi checkpoint.

Có thể bật từ dòng lệnh bằng `--vlm --vlm-model qwen3.5:4b --vlm-limit 0` để xử lý tất cả ảnh đủ điều kiện. Phiên bản này tích hợp Ollama cục bộ. Các ảnh PDF render và API server riêng chưa nằm trong luồng thử.
