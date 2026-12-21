"""AERO OCR V2 — package cô lập (Phase 01: Minimal Foundation + Image Intelligence).

Điểm vào của app nằm ở compat, luồng xử lý ở controller.
imaging đọc ảnh, biến đổi tọa độ và phục hồi nét chữ.
regions phát hiện, đối chiếu và ghép vùng chữ.
recognizers quản lý engine, đọc chữ và chọn kết quả.
quality kiểm tra kết quả và phục hồi vùng bị bỏ sót.

Quy tắc cách ly (MASTER_SPEC/ARCHITECTURE): package này không import app/,
pipeline/, core/ocr/, core/processing/ trong production flow; legacy không biết
AERO tồn tại. `AeroConfig.enabled` mặc định False — V2 không tự bật.
Evidence chỉ lưu METADATA mặc định (Amendment 7, DEVELOPMENT_RULES 7.4):
không persist ảnh khách hàng/crops/text trích xuất cho tới khi có privacy policy.
"""

AERO_VERSION = "01"
