"""Identify the applications declared by DXF proxy classes."""

from collections import Counter

from ezdxf.lldxf.const import DXFKeyError


def _class_id(entity):
    tags = getattr(entity, "acdb_proxy_entity", None)
    if tags is None:
        extended = getattr(entity, "xtags", None)
        if extended is not None:
            subclass = (
                "AcDbProxyObject" if entity.dxftype() == "ACAD_PROXY_OBJECT"
                else "AcDbProxyEntity"
            )
            try:
                tags = extended.get_subclass(subclass)
            except DXFKeyError:
                pass
    return next((tag.value for tag in (tags or ()) if tag.code == 91), None)


def inventory_proxy_classes(doc):
    # DXF assigns IDs starting at 500 in CLASSES section order.
    classes = dict(enumerate(doc.classes, start=500))
    counts = Counter()
    for block in doc.blocks:
        if block.is_modelspace:
            location = "modelspace"
        elif block.is_any_layout:
            location = "paperspace"
        else:
            location = "block_definition"
        for entity in block:
            if entity.dxftype() == "ACAD_PROXY_ENTITY":
                counts[(location, _class_id(entity))] += 1
    for entity in doc.objects:
        if entity.dxftype() == "ACAD_PROXY_OBJECT":
            counts[("objects", _class_id(entity))] += 1

    rows = []
    for (location, class_id), count in counts.items():
        entry = classes.get(class_id)
        rows.append({
            "location": location,
            "class_id": class_id,
            "count": count,
            "dxf_class": entry.dxf.name if entry is not None else None,
            "cpp_class": entry.dxf.cpp_class_name if entry is not None else None,
            "application": entry.dxf.app_name if entry is not None else None,
        })
    return rows
