# Đọc Revit và IFC trong Silver

Cài IfcOpenShell vào Python xử lý. Ví dụ với môi trường GPU hiện có:

```powershell
python -m pip install --user '.\pipeline[bim]'
```

- Với `model.ifc`, Silver đọc trực tiếp.
- Với `model.rvt`, xuất IFC từ đúng phiên bản mô hình trong Revit và lưu bản xuất cạnh nó bằng tên `model.rvt.ifc`. Đưa `model.rvt` vào template để giữ nguyên đường dẫn và mã định danh RVT trong bản ghi Silver.
- Khi dùng chế độ quét thư mục, cả RVT và IFC đều được lập danh sách. Dùng template chỉ chứa RVT nếu chỉ muốn một bản ghi.

Silver đưa tên dự án, tên tầng và số cấu kiện theo lớp IFC vào `chunks` rồi xuất theo nhóm `rvt` hoặc `ifc`. Kết quả trích xuất được ghi `PARTIAL`. Nếu thiếu IFC đi kèm hoặc IFC cũ hơn RVT, bản ghi RVT được báo `UNSUPPORTED` trên trang **Xuất kết quả** với hướng dẫn xuất lại. Bản hiện tại cần IFC được xuất sẵn từ Revit.
