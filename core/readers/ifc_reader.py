"""Trích xuất thông tin BIM có thể tìm kiếm từ mô hình IFC."""

from collections import Counter, defaultdict

from .base_reader import chunk


def read(path, ext=None, ocr=None):
    try:
        import ifcopenshell
        from ifcopenshell.util.element import get_container
    except ModuleNotFoundError as error:
        if error.name != "ifcopenshell":
            raise
        return [], None, "Cần cài IfcOpenShell vào Python xử lý để đọc IFC.", "FAILED", False

    model = ifcopenshell.open(str(path))
    projects = [item.Name for item in model.by_type("IfcProject") if item.Name]
    storeys = [item.Name for item in model.by_type("IfcBuildingStorey") if item.Name]
    chunks = [chunk(1, (
        f"Mô hình BIM {path.name}. Schema: {model.schema}. "
        f"Dự án: {', '.join(projects) or 'chưa có tên'}. "
        f"Tầng: {', '.join(storeys) or 'chưa có tên tầng'}."
    ), "Tổng quan mô hình BIM")]
    groups = defaultdict(Counter)
    for element in model.by_type("IfcElement"):
        storey = get_container(element, ifc_class="IfcBuildingStorey")
        floor = (storey.Name or storey.GlobalId) if storey else "Chưa gán tầng"
        groups[floor][element.is_a()] += 1
    for floor, counts in sorted(groups.items()):
        inventory = ", ".join(f"{kind}: {count}" for kind, count in sorted(counts.items()))
        chunks.append(chunk(len(chunks) + 1, f"Tầng {floor}. Cấu kiện: {inventory}.", "Thống kê cấu kiện BIM"))
    return chunks, None, "Đã đọc cấu trúc mô hình và thống kê cấu kiện từ IFC.", "PARTIAL", False
