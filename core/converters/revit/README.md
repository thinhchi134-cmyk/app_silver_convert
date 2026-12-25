# Đọc Revit và IFC trong Silver

## RVT độc lập

Cài binding Python `rvt-rs` vào đúng Python mà app sử dụng:

```powershell
& $silverPython -m pip install --user 'rvt>=0.29,<0.30'
```

Reader mở RVT trực tiếp, lấy metadata đã lọc thông tin người dùng/đường dẫn, số lượng phần tử theo lớp, và **gom tên vật liệu**: chunk 1 là metadata, chunk 2 là danh sách tên Material dedup (lọc tên auto-sinh của Revit: `Render Material R-G-B`, `Phase-*`, `Grade-*`). Phần tử chỉ có ID số (Wall/Floor/StructuralFraming…) không đưa vào record vì không phục vụ tìm kiếm — quyết định user 25/12/2026. Giới hạn chỉnh được: `SILVER_RVT_MAX_ELEMENTS` (20.000 phần tử quét), `SILVER_RVT_MAX_CHUNK_CHARS` (8.000 ký tự/chunk) và `SILVER_RVT_MAX_FILE_BYTES`.

Độ hỗ trợ phụ thuộc phiên bản Revit. Nếu không giải mã được phần tử, app thử lấy lịch phần tử CSV; nếu chỉ đọc được metadata, record được đánh dấu `METADATA_ONLY`. File rỗng trả về `EMPTY`. File trên giới hạn dung lượng được ghi metadata và đánh dấu `METADATA_ONLY`; có thể tăng `SILVER_RVT_MAX_FILE_BYTES` nếu máy đủ RAM. `rvt-rs` nạp file vào bộ nhớ, vì vậy nên thử trên bản sao trước khi chạy lô lớn.

## IFC

Cài IfcOpenShell vào Python xử lý. Ví dụ với môi trường GPU hiện có:

```powershell
python -m pip install --user '.\pipeline[bim]'
```

- Với `model.ifc`, Silver đọc trực tiếp.
- Với `model.rvt`, reader trực tiếp dùng `rvt-rs`; không cần IFC đi kèm hay cài Revit.
- IFC vẫn được đọc trực tiếp bằng IfcOpenShell.
- Khi dùng chế độ quét thư mục, cả RVT và IFC đều được lập danh sách. Dùng template chỉ chứa RVT nếu chỉ muốn một bản ghi RVT.
