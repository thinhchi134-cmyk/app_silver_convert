"""Lay text thoi tu file CAD: chi lay noi dung cac block/layout CO Y NGHIA.

Quet toan bo file (moi block dinh nghia + moi layout), thu thap chung
TEXT/MTEXT/ATTRIB/ATTDEF, sau do CHI GIU block/layout nao co tu
MIN_CONTENT_LINES dong "noi dung that" tro len (dong >= 3 ky tu va co
chu cai — loai so hieu do dai, ky hieu ngan nhu '1', '101', 'N', '-').
Cac block chi chua nhan tag/ky hieu/kich thuoc (Tag, Symbol, Callout,
truoc, chi Tiet, block an danh *U*/*D*...) bi bo va liet ke cuoi file.

DWG duoc chuyen sang DXF bang ODA File Converter truoc khi ezdxf doc.
Khong sua encoding, khong xu ly geometry.

Cach dung:
    python tools/cad_text_only.py <file.dwg|file.dxf>
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ODA_DEFAULT = r"C:\Program Files\ODA\ODAFileConverter 27.10.0\ODAFileConverter.exe"
LAYOUT_BLOCKS = ("*Model_Space",)
MIN_CONTENT_LINES = 5


def convert_dwg(src: Path, oda: Path) -> Path:
    """DWG -> DXF qua ODA File Converter, dat trong thu muc tam."""
    tmp = Path(tempfile.mkdtemp(prefix="cad_text_"))
    inp, out = tmp / "in", tmp / "out"
    inp.mkdir()
    out.mkdir()
    drawing = inp / "drawing.dwg"
    drawing.write_bytes(src.read_bytes())
    proc = subprocess.run(
        [str(oda), str(inp), str(out), "ACAD2018", "DXF", "0", "1", "*.dwg"],
        capture_output=True, text=True, timeout=180)
    produced = out / "drawing.dxf"
    if not produced.is_file():
        sys.exit(f"ODA khong tao ra DXF (exit={proc.returncode}): "
                 f"{(proc.stderr or proc.stdout)[-300:]}")
    return produced


def _entity_text(ent):
    kind = ent.dxftype()
    if kind == "TEXT":
        return str(ent.dxf.text)
    if kind == "MTEXT":
        return ent.plain_text()
    if kind in ("ATTRIB", "ATTDEF"):
        return str(ent.dxf.text)
    return None


def _is_meaningful(line: str) -> bool:
    """Dong 'noi dung that': >= 3 ky tu va co chu cai (Unicode)."""
    return len(line) >= 3 and any(ch.isalpha() for ch in line)


def extract_text(dxf: Path):
    """Tra ve (giu, bo).

    giu  = [(nhan, [dong text]), ...]  block/layout duoc giu, day du dong.
    bo   = [(nhan, so_dong, so_dong_noi_dung), ...]  bi loai va ly do so luong.
    """
    import ezdxf
    doc = ezdxf.readfile(str(dxf))
    kept, skipped = [], []
    for block in doc.blocks:
        name = block.name
        is_layout = name in LAYOUT_BLOCKS or name.startswith("*Paper_Space")
        lines, seen = [], set()
        for ent in block:
            text = _entity_text(ent)
            if text is None:
                continue
            if is_layout and ent.dxftype() == "ATTDEF":
                continue  # chu mau cua block dinh nghia, khong thuoc layout
            text = " ".join(text.split())
            if text and text not in seen:
                seen.add(text)
                lines.append(text)
        if not lines:
            continue
        label = f"{'layout' if is_layout else 'block'}: {name}"
        meaningful = sum(1 for ln in lines if _is_meaningful(ln))
        if meaningful >= MIN_CONTENT_LINES:
            kept.append((label, lines))
        else:
            skipped.append((label, len(lines), meaningful))
    return kept, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file")
    p.add_argument("--oda", default=ODA_DEFAULT)
    a = p.parse_args()
    src = Path(a.file)
    if not src.is_file():
        sys.exit(f"Khong thay file: {src}")
    if src.suffix.lower() == ".dwg":
        dxf = convert_dwg(src, Path(a.oda))
    elif src.suffix.lower() == ".dxf":
        dxf = src
    else:
        sys.exit("Chi ho tro .dwg hoac .dxf")
    kept, skipped = extract_text(dxf)
    total = sum(len(lines) for _, lines in kept)
    print(f"File: {src.name}")
    print(f"Text giu lai: {total} dong thuoc {len(kept)} block/layout "
          f"(moi block >= {MIN_CONTENT_LINES} dong noi dung that)")
    print(f"Bo qua: {len(skipped)} block/layout chi co nhan ngan/so")
    print("=" * 60)
    for label, lines in kept:
        print(f"\n== {label} ({len(lines)}) ==")
        for line in lines:
            print(line)
    if skipped:
        print("\n" + "=" * 60)
        print("BO QUA (khong du noi dung):")
        for label, count, meaningful in skipped:
            print(f"  - {label}: {count} dong, {meaningful} dong co noi dung")


if __name__ == "__main__":
    main()