"""Render standard CAD previews and cached proxy graphics without editing sources."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _render(doc, target: Path, *, dpi: int, proxy_only: bool = False) -> None:
    """Render a DXF document, or its modelspace proxy graphics only, to PNG."""
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing import config, layout, pymupdf
    from PIL import Image

    modelspace = doc.modelspace()
    proxy_entities = [
        entity for entity in modelspace
        if entity.dxftype().upper().startswith("ACAD_PROXY")
        and getattr(entity, "proxy_graphic", b"")
    ]
    if proxy_only and not proxy_entities:
        raise ValueError("No cached proxy graphics are present in modelspace.")

    options = {
        "background_policy": config.BackgroundPolicy.WHITE,
        "color_policy": config.ColorPolicy.BLACK,
    }
    # Prefer stored proxy graphics over generic entity fallbacks when possible.
    proxy_policy = getattr(config, "ProxyGraphicPolicy", None)
    if proxy_policy is not None:
        options["proxy_graphic_policy"] = proxy_policy.PREFER

    backend = pymupdf.PyMuPdfBackend()
    frontend = Frontend(RenderContext(doc), backend, config=config.Configuration(**options))
    if proxy_only:
        proxy_handles = {entity.dxf.get("handle") for entity in proxy_entities}
        frontend.draw_layout(
            modelspace,
            filter_func=lambda entity: entity.dxf.get("handle") in proxy_handles,
        )
    else:
        frontend.draw_layout(modelspace)

    page = layout.Page(420, 297, margins=layout.Margins.all(8))
    image_data = backend.get_pixmap_bytes(page, dpi=dpi)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(image_data)
        with Image.open(temp) as image:
            rgb = image.convert("RGB")
            mask = rgb.convert("L").point(lambda value: 255 if value < 248 else 0)
            box = mask.getbbox()
            if box:
                left, top, right, bottom = box
                pad = max(12, int(max(right - left, bottom - top) * 0.025))
                box = (max(0, left - pad), max(0, top - pad),
                       min(rgb.width, right + pad), min(rgb.height, bottom + pad))
                rgb = rgb.crop(box)
            rgb.save(temp, format="PNG", optimize=True)
        temp.replace(target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def export_preview(source, dxf):
    """Write normal and proxy-only previews when CAD image export is enabled.

    Returns a manifest dictionary. The two render attempts are isolated so a
    full-model extents error does not prevent a proxy-only preview.
    """
    directory = os.environ.get("SILVER_CAD_IMAGES")
    raw_root = os.environ.get("SILVER_CAD_SOURCE")
    if not directory or not raw_root:
        return None

    source = Path(source).resolve()
    root = Path(raw_root).resolve()
    try:
        relative = source.relative_to(root)
    except ValueError:
        return None
    group = "dwg" if relative.suffix.casefold() == ".dwg" else "dwg-nhan-dien"
    name = relative.stem + ".png" if relative.suffix.casefold() == ".dwg" else relative.name + ".png"
    destination = Path(directory).resolve()
    target = destination / group / relative.parent / name
    try:
        target.parent.resolve().relative_to(destination)
    except ValueError as error:
        raise ValueError("CAD preview destination is outside the job output directory.") from error

    result = {
        "preview_path": None,
        "proxy_preview_path": None,
        "proxy_entity_count": 0,
        "proxy_graphics_rendered": 0,
        "preview_error": None,
        "proxy_preview_error": None,
    }
    doc = None
    proxy_entities = []
    proxy_graphics = []
    try:
        import ezdxf

        doc = ezdxf.readfile(dxf)
        proxy_entities = [
            entity for entity in doc.modelspace()
            if entity.dxftype().upper().startswith("ACAD_PROXY")
        ]
        proxy_graphics = [
            entity for entity in proxy_entities if getattr(entity, "proxy_graphic", b"")
        ]
        result["proxy_entity_count"] = len(proxy_entities)
        result["proxy_graphics_rendered"] = len(proxy_graphics)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        result["preview_error"] = message
        result["proxy_preview_error"] = message

    if doc is not None:
        try:
            _render(doc, target, dpi=254)
            result["preview_path"] = str(target)
        except Exception as error:
            result["preview_error"] = f"{type(error).__name__}: {error}"
            print(f"CAD preview failed for {source.name}: {result['preview_error']}", flush=True)

        if proxy_graphics:
            proxy_target = target.with_name(target.stem + ".proxy-only.png")
            try:
                _render(doc, proxy_target, dpi=254, proxy_only=True)
                result["proxy_preview_path"] = str(proxy_target)
            except Exception as error:
                result["proxy_preview_error"] = f"{type(error).__name__}: {error}"
                print(f"Proxy preview failed for {source.name}: {result['proxy_preview_error']}", flush=True)
        else:
            result["proxy_preview_error"] = (
                f"No cached proxy graphics to render (proxy entities: {len(proxy_entities)})."
            )
    return result
