"""Trích xuất thông tin BIM có thể tìm kiếm từ mô hình IFC."""

from collections import Counter, defaultdict
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .base_reader import chunk


def write_elements(path, model, elements):
    output = os.environ.get("SILVER_IFC_ELEMENTS")
    root = os.environ.get("SILVER_IFC_SOURCE")
    if not output or not root or not path.is_relative_to(root):
        return None
    from ifcopenshell.util.element import get_container
    from ifcopenshell.util.placement import get_local_placement
    from ifcopenshell.util.unit import calculate_unit_scale, get_project_unit

    scale = calculate_unit_scale(model) if get_project_unit(model, "LENGTHUNIT") else None
    relative = path.relative_to(root)
    destination = Path(output)
    target = destination / relative.with_name(relative.name + ".elements.jsonl")
    if not target.parent.resolve().is_relative_to(destination):
        raise ValueError("Đường dẫn xuất cấu kiện nằm ngoài thư mục kết quả.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=target.parent,
                                suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            for element in elements:
                floor = get_container(element, ifc_class="IfcBuildingStorey")
                placement = element.ObjectPlacement
                xyz = [None, None, None]
                if placement and placement.is_a("IfcLocalPlacement"):
                    try:
                        values = [float(value) * (scale if scale is not None else 1)
                                  for value in get_local_placement(placement)[:3, 3]]
                        if all(isfinite(value) for value in values):
                            xyz = values
                    except (AttributeError, IndexError, TypeError, ValueError, RecursionError):
                        pass
                row = {
                    "file_path": str(path), "global_id": element.GlobalId,
                    "ifc_class": element.is_a(), "name": element.Name,
                    "storey": (floor.Name or floor.GlobalId) if floor else None,
                    "x": xyz[0], "y": xyz[1], "z": xyz[2],
                    "unit": "m" if scale is not None else None,
                    "coordinate_system": "ifc_model",
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return target.relative_to(destination.parent)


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
    elements = model.by_type("IfcElement")
    for element in elements:
        storey = get_container(element, ifc_class="IfcBuildingStorey")
        floor = (storey.Name or storey.GlobalId) if storey else "Chưa gán tầng"
        groups[floor][element.is_a()] += 1
    for floor, counts in sorted(groups.items()):
        inventory = ", ".join(f"{kind}: {count}" for kind, count in sorted(counts.items()))
        chunks.append(chunk(len(chunks) + 1, f"Tầng {floor}. Cấu kiện: {inventory}.", "Thống kê cấu kiện BIM"))
    detail = "Đã đọc cấu trúc mô hình và thống kê cấu kiện từ IFC."
    exported = write_elements(path.resolve(), model, elements)
    if exported:
        detail += f" Tọa độ cấu kiện: {exported}."
    return chunks, None, detail, "PARTIAL", False
