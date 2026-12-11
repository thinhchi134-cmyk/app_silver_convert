"""Create a debug DXF copy with verified legacy Vietnamese text as Unicode."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

from core.converters.cad.oda_converter import _legacy_encoding_hint
from core.export.cad_debug_export import _render_png, _text
from core.processing.text_correction import _has_legacy_cad_glyphs, _source_repair


TEXT_TYPES = {"TEXT", "MTEXT", "ATTRIB", "ATTDEF"}


def make_unicode_copy(source: Path, out_dir: Path, *, font_name: str = "Arial.ttf",
                      allow_unresolved: tuple[str, ...] = (), output_stem: str | None = None) -> dict:
    import ezdxf

    doc = ezdxf.readfile(str(source))
    proxy_objects = [
        entity for entity in doc.entitydb.values()
        if entity.is_alive and entity.dxftype().upper().startswith("ACAD_PROXY")
    ]
    styles = {str(style.dxf.name): style for style in doc.styles}
    groups: dict[tuple[str, str, str], list] = defaultdict(list)

    # Walk all entities, including block definitions and anonymous dimension
    # blocks, so text outside Model Space is not silently missed.
    for entity in list(doc.entitydb.values()):
        if not entity.is_alive or entity.dxftype() not in TEXT_TYPES:
            continue
        style_name = str(entity.dxf.get("style", "Standard"))
        style = styles.get(style_name)
        font = str(style.dxf.get("font", "") if style else "")
        bigfont = str(style.dxf.get("bigfont", "") if style else "")
        raw = _text(entity)
        if raw:
            groups[(style_name, font, bigfont)].append((entity, raw))

    decisions = {}
    for key, values in groups.items():
        style_name, font, bigfont = key
        hint = _legacy_encoding_hint(style_name, font, bigfont)
        combined = "\n".join(raw for _, raw in values)
        _, _, diagnostics = _source_repair(
            combined,
            {"stage": "cad_dxf", "verified_encoding": hint} if hint else {"stage": "cad_dxf"},
        )
        encoding = hint
        if not encoding and diagnostics.get("accepted"):
            encoding = diagnostics.get("inferred_encoding")
        decisions[key] = {"encoding": encoding, "hint": hint, "diagnostics": diagnostics}

    allowed_values = {value.strip().casefold() for value in allow_unresolved}
    converted = 0
    audit = []
    convert_style_names = set()
    for key, values in groups.items():
        encoding = decisions[key]["encoding"]
        if encoding not in {"tcvn3", "vni"}:
            continue
        style_name, font, bigfont = key
        candidates = []
        blocked = False
        for entity, raw_display in values:
            raw = str(entity.dxf.get("text", "") or "")
            allowed_exception = raw.strip().casefold() in allowed_values
            clean, rules, analysis = _source_repair(
                raw, {"stage": "cad_dxf", "verified_encoding": encoding}
            )
            if clean == raw and not allowed_exception and (
                _has_legacy_cad_glyphs(raw) or any(ord(char) > 127 for char in raw)
            ):
                blocked = True
            candidates.append((entity, raw, clean, rules, analysis, allowed_exception))

        # Don't mix Unicode and legacy-encoded strings under one style. If
        # even one text entity still looks encoded but could not be decoded,
        # leave that whole style and its font untouched for manual review.
        apply_group = not blocked and any(clean != raw for _, raw, clean, _, _, _ in candidates)
        if apply_group:
            convert_style_names.add(style_name)
        for entity, raw, candidate, rules, analysis, allowed_exception in candidates:
            clean = candidate if apply_group and not allowed_exception else raw
            if clean != raw:
                entity.dxf.text = clean
                converted += 1
            audit.append({
                "handle": str(entity.dxf.get("handle", "")),
                "entity_type": entity.dxftype(), "style": style_name,
                "source_font": font, "source_bigfont": bigfont,
                "encoding": encoding, "raw": raw, "source_display_text": raw_display,
                "unicode_text": clean, "unicode_display_text": _text(entity),
                "candidate_unicode_text": candidate,
                "changed": clean != raw, "style_conversion_applied": apply_group,
                "allowed_unresolved_exception": allowed_exception,
                "style_blocked_by_unresolved_text": blocked, "rules": rules,
                "encoding_analysis": analysis,
            })

    for style_name in convert_style_names:
        style = styles.get(style_name)
        if style:
            style.dxf.font = font_name
            if style.dxf.hasattr("bigfont"):
                style.dxf.bigfont = ""

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem or source.stem
    dxf_out = out_dir / f"{stem}.unicode.dxf"
    jsonl_out = out_dir / f"{stem}.unicode_text_debug.jsonl"
    png_out = out_dir / f"{stem}.unicode.png"
    md_out = out_dir / f"{stem}.unicode.md"
    source_copy = None
    if proxy_objects:
        # ezdxf cannot round-trip custom proxy payloads. Preserve source bytes and
        # do not publish a rewritten DXF that silently drops those entities.
        source_copy_path = out_dir / f"{stem}.source.dxf"
        shutil.copy2(source, source_copy_path)
        source_copy = str(source_copy_path.resolve())
    else:
        doc.saveas(dxf_out)
    with jsonl_out.open("w", encoding="utf-8", newline="\n") as stream:
        for row in audit:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    render_error = None
    try:
        _render_png(source if proxy_objects else dxf_out, png_out, dpi=120)
    except Exception as exc:
        render_error = f"{type(exc).__name__}: {exc}"

    font_rows = [
        {"style": key[0], "font": key[1], "encoding": value["encoding"],
         "hint": value["hint"], "entities": len(groups[key])}
        for key, value in decisions.items()
    ]
    summary = {
        "source_dxf": str(source.resolve()),
        "debug_dxf": str(dxf_out.resolve()) if not proxy_objects else None,
        "source_dxf_copy": source_copy,
        "proxy_object_count": len(proxy_objects),
        "proxy_objects_preserved": bool(proxy_objects),
        "preview_may_omit_proxy_graphics": bool(proxy_objects),
        "unicode_dxf_skipped_reason": (
            "Proxy objects detected; rewritten DXF skipped to preserve unknown custom payloads."
            if proxy_objects else None
        ),
        "font_name": font_name, "text_groups": len(groups),
        "converted_entities": converted,
        "converted_styles": sorted(convert_style_names), "fonts": font_rows,
        "files": {"dxf": str(dxf_out.resolve()) if not proxy_objects else None,
                  "source_dxf_copy": source_copy,
                  "jsonl": str(jsonl_out.resolve()),
                  "markdown": str(md_out.resolve()),
                  "image": str(png_out.resolve()) if not render_error else None},
        "render_error": render_error,
    }
    md = [f"# B\u1ea3n DXF debug Unicode: {source.name}", "",
          "B\u1ea3n sao d\u00f9ng \u0111\u1ec3 ki\u1ec3m tra; kh\u00f4ng ghi \u0111\u00e8 DXF/DWG ngu\u1ed3n.", "",
          f"- Entity text \u0111\u00e3 chuy\u1ec3n: {converted}",
          f"- Font \u0111\u00edch: `{font_name}`",
          (f"- DXF Unicode debug: `{dxf_out.name}`" if not proxy_objects
           else f"- Proxy object ph\u00e1t hi\u1ec7n: {len(proxy_objects)}; kh\u00f4ng ghi DXF Unicode \u0111\u1ec3 tr\u00e1nh l\u00e0m m\u1ea5t proxy."),
          (f"- B\u1ea3n DXF ngu\u1ed3n byte-for-byte: `{Path(source_copy).name}`" if source_copy else ""),
          ("- PNG debug c\u00f3 th\u1ec3 kh\u00f4ng hi\u1ec3n th\u1ecb proxy graphics." if proxy_objects else ""),
          f"- JSONL \u0111\u1ed1i chi\u1ebfu raw/Unicode: `{jsonl_out.name}`",
          f"- \u1ea2nh render: `{png_out.name}`" if not render_error else f"- L\u1ed7i render: {render_error}",
          "", "## Mapping theo style", "",
          "| Style | Font ngu\u1ed3n | Encoding | Entity |", "|---|---|---|---:|"]
    md.extend(f"| `{row['style']}` | `{row['font'] or '(none)'}` | `{row['encoding'] or 'ch\u01b0a x\u00e1c nh\u1eadn'}` | {row['entities']} |"
              for row in font_rows)
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / f"{stem}.unicode.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxf", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--font", default="Arial.ttf")
    parser.add_argument(
        "--allow-unresolved", action="append", default=[],
        help="Giữ nguyên chuỗi ngoại lệ này nhưng vẫn cho phép chuyển các text khác cùng style; có thể lặp lại.",
    )
    args = parser.parse_args(argv)
    if not args.dxf.is_file():
        parser.error(f"Không tìm thấy DXF: {args.dxf}")
    result = make_unicode_copy(
        args.dxf, args.out_dir, font_name=args.font,
        allow_unresolved=tuple(args.allow_unresolved),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
