"""Xuất ảnh Model Space từ DXF vừa được ODA chuyển đổi."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def export_preview(source, dxf):
    directory = os.environ.get("SILVER_CAD_IMAGES")
    raw_root = os.environ.get("SILVER_CAD_SOURCE")
    if not directory or not raw_root:
        return None
    source = source.resolve()
    root = Path(raw_root)
    if not source.is_relative_to(root):
        return None
    relative = source.relative_to(root)
    if relative.suffix.casefold() == ".dwg":
        group, name = "dwg", relative.stem + ".png"
    else:
        group, name = "dwg-nhan-dien", relative.name + ".png"
    destination = Path(directory)
    target = destination / group / relative.parent / name
    temp = None
    try:
        from ezdxf import readfile
        from ezdxf.addons.drawing import Frontend, RenderContext
        from ezdxf.addons.drawing import config, layout, pymupdf

        if not target.parent.resolve().is_relative_to(destination):
            raise ValueError("Đường dẫn ảnh nằm ngoài thư mục xuất của job.")
        doc = readfile(dxf)
        backend = pymupdf.PyMuPdfBackend()
        options = config.Configuration(background_policy=config.BackgroundPolicy.WHITE,
                                       color_policy=config.ColorPolicy.BLACK)
        Frontend(RenderContext(doc), backend, config=options).draw_layout(doc.modelspace())
        page = layout.Page(420, 297, margins=layout.Margins.all(8))
        data = backend.get_pixmap_bytes(page, dpi=254)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
        temp.replace(target)
    except Exception as error:
        print(f"Không xuất được PNG CAD cho {source.name}: {type(error).__name__}: {error}", flush=True)
        return None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return str(target)
