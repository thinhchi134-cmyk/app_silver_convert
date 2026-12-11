"""Export drawing structure and entities directly from a DXF file to Markdown.

This is a local DXF parser: it does not read Silver JSONL, render a preview,
run OCR, or call an AI model. Requires ``ezdxf``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re


TEXT_TYPES = {"TEXT", "MTEXT", "ATTRIB", "ATTDEF", "DIMENSION"}


def _clean_text(entity) -> str:
    kind = entity.dxftype()
    try:
        if kind == "MTEXT":
            value = entity.plain_text()
        elif kind == "DIMENSION":
            value = entity.dxf.get("text", "")
            if value == "<>" or not value:
                value = entity.dxf.get("actual_measurement", "")
        else:
            value = entity.dxf.get("text", "")
    except Exception:
        value = ""
    value = str(value or "").replace("\\P", "\n").replace("\\~", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def render_dxf_markdown(dxf_path: Path, *, source_name: str | None = None,
                        max_text: int = 5000) -> str:
    """Read a DXF and produce a Markdown report from its native entities."""
    try:
        import ezdxf
    except ImportError as exc:
        raise RuntimeError("Thiếu ezdxf. Cài bằng: python -m pip install ezdxf") from exc

    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()
    entities = list(msp)
    entity_counts = Counter(e.dxftype() for e in entities)
    layer_counts = Counter(str(e.dxf.get("layer", "0")) for e in entities)
    insert_counts = Counter(str(e.dxf.get("name", "")) for e in entities
                            if e.dxftype() == "INSERT")

    text_rows: list[tuple[str, str, str]] = []
    for entity in entities:
        kind = entity.dxftype()
        if kind not in TEXT_TYPES:
            continue
        value = _clean_text(entity)
        if value:
            text_rows.append((kind, str(entity.dxf.get("layer", "0")), value))

    title = source_name or dxf_path.stem
    version = str(doc.dxfversion)
    codepage = str(doc.header.get("$DWGCODEPAGE", "unknown"))
    lines = [f"# Bản thống kê DXF: {title}", "",
             "## Nguồn", "",
             f"- Tệp DXF: `{dxf_path}`",
             f"- Phiên bản DXF: `{version}`",
             f"- Bảng mã khai báo: `{codepage}`",
             f"- Model Space: {len(entities):,} entity",
             f"- Tổng layer có entity: {len(layer_counts):,}",
             f"- Tổng block được chèn: {sum(insert_counts.values()):,}",
             f"- Entity có nội dung chữ/kích thước: {len(text_rows):,}", "",
             "## Thống kê loại đối tượng", "",
             "| Loại entity | Số lượng |", "|---|---:|"]
    lines.extend(f"| `{kind}` | {count:,} |" for kind, count in entity_counts.most_common())

    lines += ["", "## Layer", "", "| Layer | Số entity |", "|---|---:|"]
    lines.extend(f"| `{name.replace('|', '\\|')}` | {count:,} |"
                 for name, count in sorted(layer_counts.items(), key=lambda x: (-x[1], x[0].casefold())))

    lines += ["", "## Block được chèn", "", "| Tên block | Số lần chèn |", "|---|---:|"]
    if insert_counts:
        lines.extend(f"| `{name.replace('|', '\\|')}` | {count:,} |"
                     for name, count in insert_counts.most_common())
    else:
        lines.append("| *(không có INSERT)* | 0 |")

    lines += ["", "## Kiểu chữ", "", "| Style | Font |", "|---|---|"]
    styles = []
    for style in doc.styles:
        styles.append((str(style.dxf.name), str(style.dxf.get("font", "")),
                       str(style.dxf.get("bigfont", ""))))
    if styles:
        for name, font, bigfont in styles:
            suffix = f"; bigfont: `{bigfont}`" if bigfont else ""
            lines.append(f"| `{name.replace('|', '\\|')}` | `{font.replace('|', '\\|')}`{suffix} |")
    else:
        lines.append("| *(không có style)* | |")

    lines += ["", "## Text và kích thước trong bản vẽ", "",
              "Trích trực tiếp từ các entity `TEXT`, `MTEXT`, `ATTRIB`, `ATTDEF` và `DIMENSION`; không qua OCR.", ""]
    shown = text_rows[:max_text]
    if shown:
        for number, (kind, layer, value) in enumerate(shown, 1):
            escaped = value.replace("|", "\\|").replace("\n", " / ")
            lines.append(f"{number}. **{kind}** · layer `{layer}` — {escaped}")
    else:
        lines.append("Không tìm thấy text entity có nội dung.")
    if len(text_rows) > len(shown):
        lines += ["", f"> Đã giới hạn ở {len(shown):,}/{len(text_rows):,} dòng text. Dùng `--max-text` để tăng giới hạn."]

    lines += ["", "## Phạm vi và lưu ý", "",
              "Báo cáo được tạo từ dữ liệu vector và bảng cấu trúc nằm trong DXF. Nó liệt kê nội dung text, layer, block, kiểu chữ và số lượng entity; không tạo ảnh bản vẽ và không khôi phục các ký tự đã bị lỗi bảng mã trong tệp nguồn."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxf", required=True, type=Path, help="DXF cần đọc trực tiếp")
    parser.add_argument("--out", required=True, type=Path, help="Markdown đầu ra")
    parser.add_argument("--source-name", help="Tên DWG/DXF gốc để hiển thị làm tiêu đề")
    parser.add_argument("--max-text", type=int, default=5000,
                        help="Số dòng text tối đa đưa vào Markdown (mặc định: 5000)")
    args = parser.parse_args(argv)
    if not args.dxf.is_file():
        parser.error(f"Không tìm thấy DXF: {args.dxf}")
    if args.max_text < 0:
        parser.error("--max-text phải bằng hoặc lớn hơn 0")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        markdown = render_dxf_markdown(args.dxf, source_name=args.source_name,
                                       max_text=args.max_text)
        args.out.write_text(markdown, encoding="utf-8")
    except Exception as exc:
        parser.error(f"Không xuất được Markdown từ DXF: {type(exc).__name__}: {exc}")
    print(f"Markdown created: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
