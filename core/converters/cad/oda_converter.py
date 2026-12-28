"""Safe additive SVG/DWG converter for Silver. No original input modifications.
Requires ODA File Converter installed for DWG -> DXF.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, re, shutil, subprocess, tempfile
from pathlib import Path

from core.converters.cad.cad_preview import export_preview

VERSION = 'silver-auto-converter-1.1'
# Yêu cầu user 25/12/2026: block/layout có ít hơn số dòng "nội dung thật" này
# (tag, ký hiệu, kích thước kiểu '1', '101', 'N') thì bỏ qua khi quét block.
MIN_BLOCK_CONTENT_LINES = 5
# ACAD_TABLE: giới hạn mỗi bảng (số dòng / ký tự) và tổng ký tự bảng trong 1 file.
MAX_TABLE_ROWS = 2000
MAX_TABLE_CHARS = 30000
MAX_TABLE_TOTAL_CHARS = 200000
# TẠO ra các bản vẽ DXF từ DWG và trích xuất dữ liệu từ SVG/DXF, lưu kết quả vào thư mục đầu ra. Ghi nhật ký kết quả vào file JSONL và tóm tắt vào summary.json.
def records(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try: yield json.loads(line)
                except json.JSONDecodeError as e: raise ValueError(f'Line {n}: {e}')
#put (fp, value) ghi một bản ghi JSON vào file, đảm bảo không có ký tự ASCII không hợp lệ và thêm dòng mới.
def put(fp, value): fp.write(json.dumps(value, ensure_ascii=False, default=str) + '\n')
# tìm ODA File Converter trên hệ thống, nếu có spec thì kiểm tra file đó, nếu không thì tìm trong PATH và các thư mục cài đặt ODA.
def find_oda(spec=None):
    if spec:
        p=Path(spec)
        return p if p.is_file() else None
    candidates=[]
    for name in ('ODAFileConverter.exe', 'ODAFileConverter'):
        found=shutil.which(name)
        if found: candidates.append(Path(found))
    for parent in (Path('C:/Program Files/ODA'),Path('C:/Program Files (x86)/ODA')):
        if parent.exists(): candidates += list(parent.glob('**/ODAFileConverter.exe'))
    return next((p for p in candidates if p.is_file()),None)
# trích xuất dữ liệu từ file SVG, lưu kết quả vào target và trả về metadata.
def svg_extract(src, target, max_side):
    from core.converters.svg.svg_render import SVG_LIMIT, load_svg, render_png

    if src.stat().st_size > SVG_LIMIT:
        return {}, '', None, 'TOO_LARGE', 'SVG >30MB; render skipped'
    # Kiểm tra XML trước khi kết xuất và chặn tham chiếu SVG tới tài nguyên bên ngoài.
    root,repaired=load_svg(src)
    texts=[]; count=collections.Counter(); external=[]
    for e in root.iter():
        tag=e.tag.rsplit('}',1)[-1];count[tag]+=1
        if tag in ('text','tspan','title','desc'):
            t=' '.join(''.join(e.itertext()).split())
            if t and t not in texts: texts.append(t[:2000])
        for k,v in e.attrib.items():
            if k.rsplit('}',1)[-1]=='href' and (v.startswith(('http:', 'https:', 'file:', '//')) or (v and not v.startswith(('#','data:')))):
                external.append(v[:160])
    metadata={'element_counts':dict(count),'width':root.get('width'),'height':root.get('height'),'viewBox':root.get('viewBox')}
    if repaired:
        metadata['svg_repair']='missing_root_close_tag'
    if external: return metadata,'\n'.join(texts[:250]),None,'EXTERNAL_REFERENCE_BLOCKED',f'External refs ({len(external)}) not loaded; preview skipped'
    render_png(root,target,max_side)
    return metadata,'\n'.join(texts[:250]),target,'RECOVERED' if repaired else 'SUCCESS',''
# trich xuất dữ liệu từ file DXF, trả về metadata và các cụm chữ OCR. 
# Giới hạn số lượng thực thể DXF tối đa 2 triệu, số lượng block tối đa 5000, và tổng số ký tự chữ OCR tối đa 300000.
def _legacy_encoding_hint(style_name, font, bigfont=''):
    """Return an encoding only when the style/font name makes it explicit."""
    font_key = Path(str(font).replace('\\', '/')).name.casefold()
    bigfont_key = Path(str(bigfont).replace('\\', '/')).name.casefold()
    style_key = str(style_name).casefold()
    # These exact CAD font filenames are documented/listed as TCVN3 fonts.
    # Handle them before the broad "vni" substring rule: VN_VNI.SHX is
    # misleadingly named and must not be treated as VNI-Windows by name alone.
    if font_key in {'vhavan.ttf', 'vhhels.ttf', 'vn_vni.shx'}:
        return 'tcvn3'
    if bigfont_key in {'vhavan.ttf', 'vhhels.ttf', 'vn_vni.shx'}:
        return 'tcvn3'
    if 'vni' in font_key or 'vni' in bigfont_key or 'vni' in style_key:
        return 'vni'
    if ('tcvn' in font_key or 'vntime' in font_key or font_key.startswith('.vn')
            or 'tcvn' in bigfont_key or 'vntime' in bigfont_key or bigfont_key.startswith('.vn')
            or 'tcvn' in style_key or 'vntime' in style_key or style_key.startswith('.vn')):
        return 'tcvn3'
    return None


def _font_file(font, drawing_dir):
    """Find a referenced CAD font without scanning unrelated network folders."""
    value = str(font or '').strip()
    if not value:
        return None
    candidate = Path(value)
    roots = [drawing_dir]
    roots.extend(Path(item) for item in os.environ.get('SILVER_CAD_FONT_DIRS', '').split(os.pathsep) if item.strip())
    windows = os.environ.get('WINDIR')
    if windows:
        roots.append(Path(windows) / 'Fonts')
    candidates = [candidate] if candidate.is_absolute() else [root / candidate for root in roots]
    # Many DXF style records store just a basename even when the font is installed.
    candidates.extend(root / candidate.name for root in roots if candidate.name)
    for item in candidates:
        try:
            if item.is_file():
                return item.resolve()
        except OSError:
            continue
    return None


def _plain_entity_text(ent):
    """Text thô của một thực thể chữ; None với mọi loại thực thể khác."""
    kind = ent.dxftype()
    if kind == "TEXT":
        return str(ent.dxf.get("text", "") or "")
    if kind == "MTEXT":
        try:
            return ent.plain_text()
        except Exception:
            return ""
    if kind in ("ATTRIB", "ATTDEF"):
        return str(ent.dxf.get("text", "") or "")
    return None


def _is_meaningful_line(line: str) -> bool:
    """Dòng 'nội dung thật': >= 3 ký tự và có chữ cái (Unicode) — lọc số
    kích thước, nhãn ngắn kiểu '1', '101', '5000', 'N', '-', '45°'."""
    return len(line) >= 3 and any(ch.isalpha() for ch in line)


def _entity_tag(ent, code, default=''):
    """Giá trị tag gốc theo group code. ACAD_TABLE (DXFTagStorage) không được
    ezdxf nạp đầy namespace thuộc tính gốc (layer/handle), nên đọc trực tiếp
    xtags — cùng cách ezdxf internals đọc nội dung bảng."""
    try:
        for tag in ent.xtags:
            if tag.code == code:
                return tag.value
    except Exception:
        pass
    return default


def _table_content(ent):
    """Đọc nội dung ACAD_TABLE qua ezdxf; trả về (các dòng đã dọn, số hàng gốc,
    số cột gốc, có bị giới hạn không) hoặc None nếu không đọc được.

    Ô được gộp khoảng trắng/thẻ xuống dòng; ô cuối rỗng của mỗi dòng bị bỏ;
    dòng hoàn toàn rỗng bị bỏ (số hàng trong header vẫn theo mã DXF 91/92).
    """
    try:
        from ezdxf.entities.acad_table import read_acad_table_content
    except ImportError:
        return None
    try:
        raw_rows = read_acad_table_content(ent) or []
    except Exception:
        return None
    # Số hàng/cột đọc từ xtags giống read_acad_table_content của ezdxf —
    # namespace thuộc tính có thể không được nạp đầy ở một số file.
    n_rows = n_cols = 0
    try:
        acdb_table = ent.xtags.get_subclass("AcDbTable")
        n_rows = int(acdb_table.get_first_value(91, 0))
        n_cols = int(acdb_table.get_first_value(92, 0))
    except Exception:
        pass
    if not n_rows:
        n_rows = len(raw_rows)
    rows = []
    chars = 0
    truncated = False
    for raw in raw_rows:
        if len(rows) >= MAX_TABLE_ROWS:
            truncated = True
            break
        cells = [' '.join(str(cell or '').split()) for cell in raw]
        while cells and not cells[-1]:
            cells.pop()
        if not cells:
            continue
        line = ' | '.join(cells)
        if chars + len(line) + 1 > MAX_TABLE_CHARS:
            truncated = True
            break
        chars += len(line) + 1
        rows.append(line)
    return rows, n_rows, n_cols, truncated


_SEARCH_SECTIONS = {"LAYOUT": "Layout", "TITLE": "Tên bản vẽ", "VIEW": "Tên khung nhìn"}


def dxf_extract(path, *, include_entity_handles=False, placed_only=False):
    import ezdxf
    doc=ezdxf.readfile(str(path))
    counts=collections.Counter();labels=[]; blocks=[]; used_styles=set(); segments=[]
    proxy_entity_count = 0
    proxy_graphics_count = 0
    total_text_chars = 0
    msp=doc.modelspace()

    style_table = {str(style.dxf.name): style for style in doc.styles}
    layout_names = [layout.name for layout in doc.layouts if not layout.is_modelspace]
    title_tag = re.compile(r"^(?:TITLE|(?:DWG|DRAWING|SHEET)(?:TITLE|NAME)|TENBANVE|TENBV)\d*$", re.I)

    def add_text(value, style_name, layer, entity_type, handle=None):
        nonlocal total_text_chars
        value = str(value or '').strip()
        if entity_type not in _SEARCH_SECTIONS and (
                re.search(r"(?:^|[-_ .])(?:DIM(?:ENSION)?S?|KICH[-_ ]?THUOC)(?:$|[-_ .])", str(layer), re.I)
                or re.fullmatch(r"[+\-±]?\d+(?:[.,]\d+)?\s*(?:mm|cm|m|°)?", value, re.I)):
            return
        if not value or total_text_chars >= 300000:
            return
        value = value[:300000 - total_text_chars]
        total_text_chars += len(value)
        style_name = str(style_name or 'Standard')
        used_styles.add(style_name)
        style = style_table.get(style_name)
        font = str(style.dxf.get('font', '') if style else '')
        # Preserve drawing order. Combine neighboring labels only when their
        # style/font/layer match and the Silver chunk size remains manageable.
        bigfont = str(style.dxf.get('bigfont', '') if style else '')
        key = (style_name, font, bigfont, str(layer or ''), entity_type)
        if segments and segments[-1]['_key'] == key and len(segments[-1]['content']) + len(value) + 1 <= 1000:
            segments[-1]['content'] += '\n' + value
            segments[-1]['entity_count'] += 1
            segments[-1]['_handles'].append(str(handle or ''))
            segments[-1]['_parts'].append(value)
            return
        segments.append({
            '_key': key, 'content': value, 'style': style_name, 'font': font, 'bigfont': bigfont,
            'legacy_encoding': _legacy_encoding_hint(style_name, font, bigfont),
            'font_kind': Path(font.replace('\\', '/')).suffix.lower().lstrip('.') or 'unspecified',
            'font_file': str(found) if (found := _font_file(font, Path(path).parent)) else None,
            'bigfont_file': str(big_found) if (big_found := _font_file(bigfont, Path(path).parent)) else None,
            'font_available': bool(found), 'bigfont_available': bool(big_found),
            'layer': str(layer or ''), 'entity_type': entity_type, 'entity_count': 1,
            '_handles': [str(handle or '')], '_parts': [value],
        })

    tables=[];seen_table_handles=set();table_total_chars=0

    def add_table(ent):
        """Thu thập ACAD_TABLE: khử trùng theo handle, ngân sách ký tự toàn
        file; bảng không còn dòng nội dung nào thì bỏ qua."""
        nonlocal table_total_chars
        handle=str(ent.dxf.get('handle') or _entity_tag(ent, 5, ''))
        if handle and handle in seen_table_handles:
            return
        content=_table_content(ent)
        if content is None:
            return
        rows,n_rows,n_cols,truncated=content
        if not rows:
            return
        header=f'Bảng ACAD_TABLE: {n_rows} hàng × {n_cols} cột.'
        if truncated:
            header+=' (bảng quá dài, đã giới hạn)'
        body=header+'\n'+'\n'.join(rows)
        if table_total_chars>=MAX_TABLE_TOTAL_CHARS:
            return
        body=body[:MAX_TABLE_TOTAL_CHARS-table_total_chars]
        table_total_chars+=len(body)
        seen_table_handles.add(handle)
        layer=str(ent.dxf.get('layer') or _entity_tag(ent, 8, ''))
        tables.append({'content':body,'layer':layer,
                       'handle':handle,'rows':n_rows,'columns':n_cols,'truncated':truncated})

    def attributes(insert):
        for att in insert.attribs:
            if att.is_invisible:
                continue
            value = att.dxf.get('text', '')
            tag = re.sub(r"[\W_]", "", att.dxf.get('tag', ''))
            kind = "TITLE" if title_tag.fullmatch(tag) else "ATTRIB"
            if tag.upper() in {"VIEWNAME", "VIEWTITLE"}:
                kind = "VIEW"
            labels.append(value)
            add_text(value, att.dxf.get('style','Standard'), att.dxf.get('layer',''), kind, att.dxf.get('handle'))

    for layout in layout_names:
        add_text(layout, "Standard", "", "LAYOUT")
    for i,ent in enumerate(msp):
        if i>=2000000: raise ValueError('DXF too many entities; capped at 2,000,000')
        typ=ent.dxftype();counts[typ]+=1
        if typ.upper().startswith('ACAD_PROXY'):
            proxy_entity_count += 1
            if getattr(ent, 'proxy_graphic', b''):
                proxy_graphics_count += 1
        if typ=='TEXT':
            value = ent.dxf.get('text','')
            labels.append(value)
            add_text(value, ent.dxf.get('style','Standard'), ent.dxf.get('layer',''), typ, ent.dxf.get('handle'))
        elif typ=='MTEXT':
            value = ent.plain_text()
            labels.append(value)
            add_text(value, ent.dxf.get('style','Standard'), ent.dxf.get('layer',''), typ, ent.dxf.get('handle'))
        elif typ=='ACAD_TABLE':
            add_table(ent)
        elif typ=='INSERT':
            name=ent.dxf.get('name','');blocks.append(name)
            attributes(ent)

    # Follow nested inserts once, including title blocks placed on paper layouts.
    # Standalone DXF inspection can also include substantial unused definitions.
    kept_blocks=[]
    referenced = set()
    pending = list(blocks) + [layout.block_record.dxf.name for layout in doc.layouts if not layout.is_modelspace]
    while pending:
        name = pending.pop()
        if name.casefold() in referenced or name.upper().startswith("*D"):
            continue
        referenced.add(name.casefold())
        block = doc.blocks.get(name)
        if block is not None:
            pending.extend(e.dxf.name for e in block if e.dxftype() == "INSERT")
    for block in doc.blocks:
        name=block.name
        if name=='*Model_Space' or name.upper().startswith("*D"):
            continue
        is_paper=name.startswith('*Paper_Space')
        active = is_paper or name.casefold() in referenced
        if placed_only and not active:
            continue
        wanted=('TEXT','MTEXT','ATTRIB') if is_paper else ('TEXT','MTEXT','ATTDEF')
        collected=[];lines=[];seen=set()
        for ent in block:
            kind=ent.dxftype()
            if kind == 'INSERT' and active:
                attributes(ent)
            if kind == 'ATTDEF' and active and not ent.is_const:
                continue
            if kind=='ACAD_TABLE':
                # Bảng thu thập độc lập, không qua bộ lọc dòng "nội dung thật"
                add_table(ent)
                continue
            if kind not in wanted:
                continue
            value=_plain_entity_text(ent)
            if value is None:
                continue
            collected.append((ent,value))
            value=' '.join(value.split())
            if value and value not in seen:
                seen.add(value)
                lines.append(value)
        meaningful=sum(1 for line in lines if _is_meaningful_line(line))
        if not collected or (not active and meaningful < MIN_BLOCK_CONTENT_LINES):
            continue
        kept_blocks.append(name)
        for ent,value in collected:
            add_text(value, ent.dxf.get('style','Standard'), ent.dxf.get('layer',''), ent.dxftype(), ent.dxf.get('handle'))

    text_styles=[]
    # Inventory every style declared in the converted DXF, including styles
    # not referenced by visible model-space text.
    for style_name, style in sorted(style_table.items(), key=lambda item: item[0].casefold()):
        font = str(style.dxf.get('font','') if style else '')
        bigfont = str(style.dxf.get('bigfont','') if style else '')
        found = _font_file(font, Path(path).parent)
        big_found = _font_file(bigfont, Path(path).parent)
        text_styles.append({
            'style': style_name, 'font': font,
            'bigfont': bigfont,
            'font_kind': Path(font.replace('\\', '/')).suffix.lower().lstrip('.') or 'unspecified',
            'legacy_encoding': _legacy_encoding_hint(style_name, font, bigfont),
            'font_file': str(found) if found else None,
            'bigfont_file': str(big_found) if big_found else None,
            'font_available': bool(found), 'bigfont_available': bool(big_found),
            'used_in_modelspace': style_name in used_styles,
        })
    encodings={item['legacy_encoding'] for item in text_styles if item['legacy_encoding']}
    all_styles_verified=bool(text_styles) and all(item['legacy_encoding'] for item in text_styles)
    meta_font_summary = {
        'style_count': len(text_styles),
        'font_reference_count': len({item['font'].casefold() for item in text_styles if item['font']}),
        'font_files_found': sum(bool(item['font_file']) for item in text_styles),
        'bigfont_files_found': sum(bool(item['bigfont_file']) for item in text_styles),
        'encoding_hint_counts': dict(collections.Counter(
            item['legacy_encoding'] for item in text_styles if item['legacy_encoding']
        )),
    }
    # Keep per-style/layer text in original entity order so downstream mapping
    # can apply only the encoding associated with that text.
    for segment in segments:
        segment.pop('_key', None)
        if not include_entity_handles:
            segment.pop('_handles', None)
            segment.pop('_parts', None)
    meta={'layers':[l.dxf.name for l in doc.layers], 'entity_counts':dict(counts), 'block_names':sorted(set(blocks))[:5000], 'total_entities':sum(counts.values()), 'proxy_entity_count':proxy_entity_count, 'proxy_graphics_count':proxy_graphics_count, 'text_styles':text_styles, 'font_summary':meta_font_summary, 'block_text_blocks':kept_blocks, 'acad_tables':tables, 'text_segments':segments}
    if all_styles_verified and len(encodings)==1:
        meta['verified_encoding']=next(iter(encodings))
    meta["layout_names"] = layout_names
    return meta,'\n'.join(filter(None,labels))[:300000]
# chuyển đổi file DWG sang DXF sử dụng ODA File Converter.
def dwg_convert(src, output, oda, version='ACAD2018', timeout=180):
    # Đưa từng bản vẽ vào thư mục riêng để tránh trùng tên và chỉ chuyển bản vẽ cần xử lý cho ODA.
    with tempfile.TemporaryDirectory(prefix='silver_dwg_') as td:
        td=Path(td); inp=td/'input'; out=td/'output';inp.mkdir();out.mkdir()
        copied=inp/'drawing.dwg';shutil.copy2(src,copied)
        args=[str(oda),str(inp),str(out),version,'DXF','0','1','*.dwg']
        cp=subprocess.run(args,capture_output=True,text=True,errors='replace',timeout=timeout)
        produced=out/'drawing.dxf'
        if not produced.is_file() or produced.stat().st_size==0:
            raise RuntimeError(f'ODA did not produce DXF (exit={cp.returncode}): {(cp.stderr or cp.stdout)[-450:]}')
        shutil.copy2(produced,output)
        conversion = {'oda_exit_code':cp.returncode,'dxf_bytes':output.stat().st_size}
        preview = export_preview(src, output)
        if preview:
            conversion.update(preview)
        return conversion


def read_dwg_modelspace(path, oda_path=None, *, temp_dir=None):
    oda = find_oda(oda_path)
    if not oda:
        return [], None, "Không tìm thấy ODA File Converter để đọc bản vẽ DWG.", "UNSUPPORTED", False
    with tempfile.TemporaryDirectory(prefix="silver_dwg_text_", dir=temp_dir) as directory:
        drawing = Path(directory) / "drawing.dxf"
        conversion = dwg_convert(path, drawing, oda)
        chunks, pages, detail, status, complete = read_dxf_modelspace(
            drawing, source_format="DWG", source_name=str(Path(path).resolve()),
        )
        if conversion.get("preview_path"):
            detail = f"{detail} Ảnh xem trước: {conversion['preview_path']}"
        if conversion.get("proxy_preview_path"):
            detail += f" Proxy graphics preview: {conversion['proxy_preview_path']}"
        return chunks, pages, detail, status, complete


def _unicode_debug_copy(path, source_name):
    """Create sidecar diagnostics and a Unicode DXF only when proxy-safe."""
    debug_root = os.environ.get("SILVER_CAD_UNICODE_DEBUG_DIR")
    if not debug_root:
        return None
    from core.converters.cad.cad_unicode_copy import make_unicode_copy

    source_identity = str(source_name or path)
    source_name = Path(source_identity).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(source_name).stem).strip("-._") or "drawing"
    identity = hashlib.sha256(source_identity.casefold().encode("utf-8")).hexdigest()[:10]
    return make_unicode_copy(
        Path(path), Path(debug_root),
        allow_unresolved=("B\u00a3N TRONG", "B\u00a3N ngo\u00e0i"),
        output_stem=f"{safe_name[:80]}-{identity}",
    )


def read_dxf_modelspace(path, *, source_format="DXF", source_name=None):
    source_path = Path(path)
    unicode_summary = None
    try:
        unicode_summary = _unicode_debug_copy(source_path, source_name or path)
    except Exception as error:
        # Debug conversion is additive: a failure must not discard normal CAD extraction.
        unicode_summary = {"error": f"{type(error).__name__}: {error}"}

    # Read inventory and text from the original DXF. A Unicode rewrite may omit
    # proxy/custom entities that ezdxf cannot round-trip.
    metadata, text = dxf_extract(source_path, include_entity_handles=True, placed_only=source_format == "DWG")
    unicode_by_handle = {}
    audit_path = (unicode_summary or {}).get("files", {}).get("jsonl")
    if audit_path:
        try:
            with Path(audit_path).open(encoding="utf-8") as audit_stream:
                for line in audit_stream:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if item.get("changed") and item.get("handle"):
                        unicode_by_handle[item["handle"]] = item.get(
                            "unicode_display_text", item.get("unicode_text", "")
                        )
        except (OSError, ValueError, TypeError):
            unicode_by_handle = {}

    for segment in metadata.get("text_segments", []):
        handles = segment.get("_handles", [])
        parts = segment.get("_parts", [segment.get("content", "")])
        converted_parts = [unicode_by_handle.get(handle, part) for handle, part in zip(handles, parts)]
        if converted_parts:
            segment["content"] = "\n".join(converted_parts)
        segment.pop("_handles", None)
        segment.pop("_parts", None)

    detail = (
        f"{source_format} Model Space: {metadata['total_entities']:,} entities, "
        f"{len(metadata['layers']):,} layers, {len(metadata['block_names']):,} block names."
    )
    kept_blocks = metadata.get("block_text_blocks") or []
    if kept_blocks:
        detail += f" Block text: {len(kept_blocks)} block/layout kept."
    tables = metadata.get("acad_tables") or []
    if tables:
        detail += (f" Tables: {len(tables)} ACAD_TABLE extracted "
                   f"({sum(item.get('rows') or 0 for item in tables)} rows).")
    if metadata.get("proxy_entity_count"):
        detail += (
            f" Proxy entities: {metadata['proxy_entity_count']}; "
            f"cached proxy graphics: {metadata.get('proxy_graphics_count', 0)}."
        )
    if unicode_summary:
        if unicode_summary.get("debug_dxf"):
            detail += f" Unicode/debug DXF: {unicode_summary['debug_dxf']}"
        elif unicode_summary.get("proxy_object_count"):
            detail += (
                f" Preserved {unicode_summary['proxy_object_count']} ACAD_PROXY_OBJECT(s); "
                "read Silver text from the source DXF and Unicode sidecar."
            )
        else:
            detail += f" Unicode debug conversion failed; source text retained: {unicode_summary.get('error', 'unknown error')}"

    chunks = []
    for segment in metadata.get("text_segments", []):
        provenance = {
            "stage": "cad_dxf",
            "cad_font": {key: segment.get(key) for key in (
                "style", "font", "bigfont", "font_kind", "font_file", "bigfont_file",
                "font_available", "bigfont_available",
                "legacy_encoding", "layer", "entity_type", "entity_count",
            )},
        }
        if segment.get("legacy_encoding"):
            provenance["verified_encoding"] = segment["legacy_encoding"]
        chunks.append({
            "content": segment["content"],
            "section_title": _SEARCH_SECTIONS.get(segment.get("entity_type"), f"Drawing text | {segment.get('style')} | {segment.get('font') or 'font unspecified'}"),
            "page_number": None,
            "provenance": provenance,
        })
    for table in tables:
        chunks.append({
            "content": table["content"],
            "section_title": f"Drawing table | ACAD_TABLE | {table.get('layer') or '0'}",
            "page_number": None,
            "provenance": {
                "stage": "cad_dxf",
                "acad_table": {
                    "layer": table.get("layer"),
                    "rows": table.get("rows"),
                    "columns": table.get("columns"),
                    "handle": table.get("handle"),
                },
            },
        })
    return chunks, None, detail, "PARTIAL" if chunks else "METADATA_ONLY", False


def main(argv=None):
    from core.source.local_client import file_index, resolve_file

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--enrichment',type=Path,required=True)
    p.add_argument('--raw-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--oda-path',type=str)
    p.add_argument('--max-side',type=int,default=1024)
    p.add_argument('--timeout',type=int,default=180)
    a=p.parse_args(argv)
    a.raw_root = a.raw_root.resolve()
    if not a.enrichment.is_file(): p.error('enrichment JSONL not found')
    if not a.raw_root.is_dir(): p.error('raw-root folder not found')
    if a.out.resolve().is_relative_to(a.raw_root): p.error('Output must be outside raw-root')
    if a.out.exists(): p.error('Output exists; use a NEW --out folder (never overwrite)')
    if not (256<=a.max_side<=2048): p.error('--max-side must be 256..2048')
    oda=find_oda(a.oda_path)
    entries=[r for r in records(a.enrichment) if (r.get('extension') or Path(r.get('file_name','')).suffix).lower() in ('.svg','.dwg')]
    indexes = file_index(a.raw_root) if entries else None
    a.out.mkdir(parents=True)
    for sub in ('previews','converted_dxf'): (a.out/sub).mkdir()
    counter=collections.Counter()
    with (a.out/'results.jsonl').open('w',encoding='utf-8') as log, (a.out/'text_chunks.jsonl').open('w',encoding='utf-8') as txt, (a.out/'preview_manifest.jsonl').open('w',encoding='utf-8') as previews:
        for row in entries:
            uid=str(row.get('document_id') or hashlib.sha256(row['file_name'].encode()).hexdigest()[:20])
            ext=(row.get('extension') or Path(row.get('file_name','')).suffix).lower()
            src, problem = resolve_file(row, a.raw_root, *indexes)
            rec={'document_id':uid,'version_id':row.get('version_id'),'file_name':row.get('file_name'),'extension':ext,'source_path':str(src) if src else row.get('source_path'),'status':'PENDING','metadata':{},'error':None,'tool_version':VERSION}
            try:
                if not src:
                    rec.update(status='AMBIGUOUS' if problem.startswith('ambiguous') else 'MISSING', error=problem)
                elif ext=='.svg':
                    target=a.out/'previews'/f'{uid}.png'
                    meta,content,preview,status,error=svg_extract(src,target,a.max_side)
                    rec.update(status=status,metadata=meta,error=error or None)
                    if content: put(txt,{'document_id':uid,'version_id':row.get('version_id'),'chunk_id':f'{uid}:svg:text','content':content,'source_path':str(src),'locator':'svg'})
                    if preview: put(previews,{'document_id':uid,'version_id':row.get('version_id'),'preview_path':str(preview.resolve()),'source_path':str(src),'kind':'svg'})
                elif not oda: rec.update(status='NEEDS_ODA',error='Install ODA File Converter and pass --oda-path to ODAFileConverter.exe')
                else:
                    dxf=a.out/'converted_dxf'/f'{uid}.dxf'
                    conv=dwg_convert(src,dxf,oda,timeout=a.timeout)
                    meta,content=dxf_extract(dxf, placed_only=True)
                    # text_segments/acad_tables carry extracted content
                    # separately to avoid duplicating large content inside
                    # results.jsonl metadata.
                    compact_meta = {"layout_names": meta["layout_names"]}
                    rec.update(status='SUCCESS',metadata={**compact_meta,**conv},converted_path=str(dxf))
                    if conv.get("preview_path"):
                        put(previews, {
                            "document_id": uid, "version_id": row.get("version_id"),
                            "preview_path": conv["preview_path"], "source_path": str(src), "kind": "dwg",
                        })
                    if conv.get("proxy_preview_path"):
                        put(previews, {
                            "document_id": uid, "version_id": row.get("version_id"),
                            "preview_path": conv["proxy_preview_path"], "source_path": str(src),
                            "kind": "dwg-proxy-graphics",
                            "proxy_entity_count": conv.get("proxy_entity_count", 0),
                            "proxy_graphics_rendered": conv.get("proxy_graphics_rendered", 0),
                        })
                    for index, segment in enumerate(meta.get('text_segments', []), 1):
                        if not segment.get('content'):
                            continue
                        font_info = {key: segment.get(key) for key in (
                            'style', 'font', 'bigfont', 'font_kind', 'font_file', 'bigfont_file',
                            'font_available', 'bigfont_available',
                            'legacy_encoding', 'layer', 'entity_type', 'entity_count',
                        )}
                        item = {
                            'document_id':uid,'version_id':row.get('version_id'),
                            'chunk_id':f'{uid}:dxf:text:{index:06d}','content':segment['content'],
                            'source_path':str(src),
                            'locator':_SEARCH_SECTIONS.get(segment.get("entity_type"), f"dxf · style={segment.get('style')} · font={segment.get('font') or 'unspecified'}"),
                            'cad_font':font_info,
                        }
                        if segment.get('legacy_encoding'):
                            item['verified_encoding'] = segment['legacy_encoding']
                        put(txt, item)
                    for index, table in enumerate(meta.get('acad_tables', []), 1):
                        if not table.get('content'):
                            continue
                        put(txt, {
                            'document_id':uid,'version_id':row.get('version_id'),
                            'chunk_id':f'{uid}:dxf:table:{index:06d}','content':table['content'],
                            'source_path':str(src),
                            'locator':f"dxf · ACAD_TABLE · layer={table.get('layer') or '0'}",
                            'acad_table':{
                                'layer':table.get('layer'),'rows':table.get('rows'),
                                'columns':table.get('columns'),'handle':table.get('handle'),
                            },
                        })
            except Exception as exc:
                rec.update(status='ERROR',error=f'{type(exc).__name__}: {str(exc)[:500]}')
            counter[rec['status']]+=1
            put(log,rec)
            print(f"{rec['status']:<25} {rec['file_name']}")
    summary={'total':len(entries),'counts':dict(counter),'oda_detected':str(oda) if oda else None,'out':str(a.out)}
    (a.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
