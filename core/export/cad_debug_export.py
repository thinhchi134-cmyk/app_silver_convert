"""Create corrected text JSONL plus Markdown and rendered PNG debug files from DXF."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from core.converters.cad.oda_converter import _legacy_encoding_hint
from core.processing.text_correction import _source_repair


def _text(entity) -> str:
    kind = entity.dxftype()
    try:
        if kind == "MTEXT":
            value = entity.plain_text()
        elif kind == "DIMENSION":
            value = entity.dxf.get("text", "")
            if not value or value == "<>":
                try:
                    value = f"{entity.get_measurement():g}"
                except Exception:
                    value = ""
        else:
            value = entity.dxf.get("text", "")
    except Exception:
        value = ""
    return str(value or "").replace("\\P", "\n").replace("\\~", " ").strip()


def _jsonl_write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _display_cad_codes(value: str) -> tuple[str, list[str]]:
    """Translate known AutoCAD display controls in the clean copy only."""
    rules = []
    cleaned = re.sub(r"%%[UuOoKk]", "", value)
    if cleaned != value:
        rules.append("remove_autocad_format_toggle")
    symbols = {"c": "Ø", "d": "°", "p": "±"}
    converted = re.sub(r"%%([cCdDpP])", lambda m: symbols[m.group(1).casefold()], cleaned)
    if converted != cleaned:
        rules.append("convert_autocad_symbol_codes")
    return converted, rules


def _render_png(dxf_path: Path, target: Path, dpi: int) -> None:
    import ezdxf
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing import config, layout, pymupdf

    doc = ezdxf.readfile(dxf_path)
    backend = pymupdf.PyMuPdfBackend()
    options = config.Configuration(
        background_policy=config.BackgroundPolicy.WHITE,
        color_policy=config.ColorPolicy.BLACK,
    )
    Frontend(RenderContext(doc), backend, config=options).draw_layout(doc.modelspace())
    page = layout.Page(420, 297, margins=layout.Margins.all(8))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(backend.get_pixmap_bytes(page, dpi=dpi))
    # CAD coordinates often leave the drawing as a small island on a large
    # sheet. Trim only white page margins so the debug image is practical to view.
    from PIL import Image
    with Image.open(target) as image:
        rgb = image.convert("RGB")
        thresholded = rgb.convert("L").point(lambda value: 255 if value < 248 else 0)
        box = thresholded.getbbox()
        if box:
            left, top, right, bottom = box
            pad = max(12, int(max(right - left, bottom - top) * 0.025))
            box = (max(0, left - pad), max(0, top - pad),
                   min(rgb.width, right + pad), min(rgb.height, bottom + pad))
            rgb.crop(box).save(target, format="PNG", optimize=True)


def export_dxf_debug(dxf_path: Path, out_dir: Path, *, source_name: str | None = None,
                     dpi: int = 120) -> dict:
    import ezdxf

    doc = ezdxf.readfile(dxf_path)
    modelspace = doc.modelspace()
    style_table = {str(s.dxf.name): s for s in doc.styles}
    entities = list(modelspace)
    type_counts = Counter(e.dxftype() for e in entities)
    layer_counts = Counter(str(e.dxf.get("layer", "0")) for e in entities)

    text_entities = []
    for entity in entities:
        if entity.dxftype() in {"TEXT", "MTEXT", "ATTRIB", "ATTDEF", "DIMENSION"}:
            text_entities.append(entity)
        if entity.dxftype() == "INSERT":
            text_entities.extend(entity.attribs)

    extracted = []
    by_style: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for entity in text_entities:
        kind = entity.dxftype()
        if kind not in {"TEXT", "MTEXT", "ATTRIB", "ATTDEF", "DIMENSION"}:
            continue
        raw = _text(entity)
        if not raw:
            continue
        if kind == "DIMENSION":
            dimstyle_name = str(entity.dxf.get("dimstyle", "Standard"))
            dimstyle = doc.dimstyles.get(dimstyle_name) if dimstyle_name in doc.dimstyles else None
            style_name = str(dimstyle.dxf.get("dimtxsty", "Standard") if dimstyle else "Standard")
        else:
            style_name = str(entity.dxf.get("style", "Standard"))
        style = style_table.get(style_name)
        font = str(style.dxf.get("font", "") if style else "")
        bigfont = str(style.dxf.get("bigfont", "") if style else "")
        key = (style_name, font, bigfont)
        record_index = len(extracted)
        by_style[key].append(record_index)
        extracted.append({
            "entity_handle": str(entity.dxf.get("handle", "")),
            "entity_type": kind,
            "layer": str(entity.dxf.get("layer", "0")),
            "style": style_name,
            "font": font,
            "bigfont": bigfont,
            "raw_text": raw,
        })

    style_decisions = {}
    for (style, font, bigfont), indexes in by_style.items():
        hint = _legacy_encoding_hint(style, font, bigfont)
        combined = "\n".join(extracted[i]["raw_text"] for i in indexes)
        _, _, diagnostics = _source_repair(
            combined,
            {"stage": "cad_dxf", "verified_encoding": hint} if hint else {"stage": "cad_dxf"},
        )
        encoding = hint
        if not encoding and diagnostics.get("accepted"):
            encoding = diagnostics.get("inferred_encoding")
        style_decisions[(style, font, bigfont)] = {
            "encoding": encoding,
            "hint": hint,
            "group_diagnostics": diagnostics,
            "entity_count": len(indexes),
        }

    changed = 0
    unresolved = 0
    for row in extracted:
        key = (row["style"], row["font"], row["bigfont"])
        decision = style_decisions[key]
        provenance = {"stage": "cad_dxf"}
        if decision["encoding"]:
            provenance["verified_encoding"] = decision["encoding"]
        corrected, rules, diagnostics = _source_repair(row["raw_text"], provenance)
        corrected, display_rules = _display_cad_codes(corrected)
        row["corrected_text"] = corrected
        row["content"] = corrected
        row["encoding"] = decision["encoding"] or "unknown_or_not_legacy"
        row["encoding_source"] = "font_style" if decision["hint"] else (
            "style_group_inference" if decision["encoding"] else "not_confirmed"
        )
        row["confidence"] = diagnostics.get("confidence", 0.0)
        row["decision"] = "corrected" if corrected != row["raw_text"] else (
            "unchanged_no_mapping" if decision["encoding"] else "needs_review_or_native_text"
        )
        row["rules"] = rules + display_rules
        row["encoding_analysis"] = diagnostics
        if corrected != row["raw_text"]:
            changed += 1
        if row["decision"] == "needs_review_or_native_text":
            unresolved += 1

    fonts = []
    for style, item in sorted(style_table.items(), key=lambda pair: pair[0].casefold()):
        font = str(item.dxf.get("font", ""))
        bigfont = str(item.dxf.get("bigfont", ""))
        key = (style, font, bigfont)
        decision = style_decisions.get(key, {})
        fonts.append({
            "style": style,
            "font": font,
            "bigfont": bigfont,
            "encoding_hint": _legacy_encoding_hint(style, font, bigfont),
            "selected_encoding": decision.get("encoding"),
            "entities": decision.get("entity_count", 0),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source_name or dxf_path.stem).stem
    jsonl_path = out_dir / f"{stem}.text_debug.jsonl"
    md_path = out_dir / f"{stem}.debug.md"
    png_path = out_dir / f"{stem}.debug.png"
    _jsonl_write(jsonl_path, extracted)
    render_error = None
    try:
        _render_png(dxf_path, png_path, dpi)
    except Exception as exc:
        render_error = f"{type(exc).__name__}: {exc}"

    lines = [f"# Kiểm tra trích xuất CAD: {source_name or dxf_path.name}", "",
             "## Tệp debug", "",
             f"- JSONL text: `{jsonl_path.name}` (raw, text đã sửa, font/style và quyết định từng entity)",
             f"- Ảnh bản vẽ: `{png_path.name}`" if not render_error else f"- Ảnh bản vẽ: không tạo được ({render_error})",
             f"- DXF nguồn: `{dxf_path}`", "",
             "## Tổng quan", "",
             f"- Phiên bản DXF: `{doc.dxfversion}`; bảng mã khai báo: `{doc.header.get('$DWGCODEPAGE', 'unknown')}`",
             f"- Entity Model Space: {len(entities):,}; layer có đối tượng: {len(layer_counts):,}",
             f"- Entity text: {len(extracted):,}; entity được sửa: {changed:,}; chưa xác nhận được mã: {unresolved:,}", "",
             "## Font và quyết định mã hóa", "",
             "| Style | Font | Encoding | Số entity |",
             "|---|---|---|---:|"]
    for font in fonts:
        lines.append(f"| `{font['style']}` | `{font['font'] or '(none)'}` | `{font['selected_encoding'] or 'chưa xác nhận'}` | {font['entities']:,} |")
    lines += ["", "## Entity counts", "", "| Loại | Số lượng |", "|---|---:|"]
    lines.extend(f"| `{kind}` | {count:,} |" for kind, count in type_counts.most_common())
    lines += ["", "## Text đã trích", "",
              "Mỗi mục giữ raw text để so sánh. Text corrected chỉ đổi khi bộ kiểm tra mã hóa chấp nhận mapping; không dùng OCR hoặc LLM.", ""]
    for index, row in enumerate(extracted, 1):
        content = re.sub(r"\s+", " ", row["corrected_text"]).replace("|", "\\|")
        lines.append(f"{index}. **{row['decision']}** · `{row['style']}` / `{row['font'] or 'font unspecified'}` · layer `{row['layer']}` — {content}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "source_dxf": str(dxf_path.resolve()), "source_name": source_name or dxf_path.name,
        "dxf_version": doc.dxfversion, "codepage": doc.header.get("$DWGCODEPAGE", "unknown"),
        "entity_counts": dict(type_counts), "layer_counts": dict(layer_counts),
        "text_entities": len(extracted), "corrected_entities": changed,
        "unresolved_or_native_entities": unresolved, "fonts": fonts,
        "files": {"jsonl": str(jsonl_path.resolve()), "markdown": str(md_path.resolve()),
                  "image": str(png_path.resolve()) if not render_error else None},
        "render_error": render_error,
    }
    (out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxf", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--source-name")
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args(argv)
    if not args.dxf.is_file():
        parser.error(f"Không tìm thấy DXF: {args.dxf}")
    if not 72 <= args.dpi <= 200:
        parser.error("--dpi phải trong khoảng 72..200")
    try:
        summary = export_dxf_debug(args.dxf, args.out_dir, source_name=args.source_name, dpi=args.dpi)
    except Exception as exc:
        parser.error(f"Xuất debug thất bại: {type(exc).__name__}: {exc}")
    print(json.dumps({"text_entities": summary["text_entities"],
                      "corrected_entities": summary["corrected_entities"],
                      "unresolved_or_native_entities": summary["unresolved_or_native_entities"],
                      "files": summary["files"], "render_error": summary["render_error"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
