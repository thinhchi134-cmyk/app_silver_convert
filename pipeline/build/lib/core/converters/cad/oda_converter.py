"""Safe additive SVG/DWG converter for Silver. No original input modifications.
Requires ODA File Converter installed for DWG -> DXF.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, re, shutil, subprocess, tempfile
from pathlib import Path

from core.converters.cad.cad_preview import export_preview

VERSION = 'silver-auto-converter-1.0'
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
def dxf_extract(path):
    import ezdxf
    doc=ezdxf.readfile(str(path))
    counts=collections.Counter();labels=[]; blocks=[]
    msp=doc.modelspace()
    for i,ent in enumerate(msp):
        if i>=2000000: raise ValueError('DXF too many entities; capped at 2,000,000')
        typ=ent.dxftype();counts[typ]+=1
        if typ=='TEXT': labels.append(ent.dxf.get('text',''))
        elif typ=='MTEXT': labels.append(ent.plain_text())
        elif typ=='INSERT':
            name=ent.dxf.get('name','');blocks.append(name)
            for att in ent.attribs: labels.append(att.dxf.get('text',''))
    meta={'layers':[l.dxf.name for l in doc.layers], 'entity_counts':dict(counts), 'block_names':sorted(set(blocks))[:5000], 'total_entities':sum(counts.values())}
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
            conversion["preview_path"] = preview
        return conversion


def read_dwg_modelspace(path, oda_path=None, *, temp_dir=None):
    oda = find_oda(oda_path)
    if not oda:
        return [], None, "Không tìm thấy ODA File Converter để đọc bản vẽ DWG.", "UNSUPPORTED", False
    with tempfile.TemporaryDirectory(prefix="silver_dwg_text_", dir=temp_dir) as directory:
        drawing = Path(directory) / "drawing.dxf"
        conversion = dwg_convert(path, drawing, oda)
        chunks, pages, detail, status, complete = read_dxf_modelspace(drawing, source_format="DWG")
        if conversion.get("preview_path"):
            detail = f"{detail} Ảnh xem trước: {conversion['preview_path']}"
        return chunks, pages, detail, status, complete


def read_dxf_modelspace(path, *, source_format="DXF"):
    metadata, text = dxf_extract(path)
    detail = (
        f"{source_format} Model Space: {metadata['total_entities']:,} đối tượng, "
        f"{len(metadata['layers']):,} layer, {len(metadata['block_names']):,} tên block."
    )
    chunks = [{"content": text, "section_title": "Drawing text", "page_number": None}] if text.strip() else []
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
                    meta,content=dxf_extract(dxf)
                    rec.update(status='SUCCESS',metadata={**meta,**conv},converted_path=str(dxf))
                    if conv.get("preview_path"):
                        put(previews, {
                            "document_id": uid, "version_id": row.get("version_id"),
                            "preview_path": conv["preview_path"], "source_path": str(src), "kind": "dwg",
                        })
                    if content: put(txt,{'document_id':uid,'version_id':row.get('version_id'),'chunk_id':f'{uid}:dxf:text','content':content,'source_path':str(src),'locator':'dxf'})
            except Exception as exc:
                rec.update(status='ERROR',error=f'{type(exc).__name__}: {str(exc)[:500]}')
            counter[rec['status']]+=1
            put(log,rec)
            print(f"{rec['status']:<25} {rec['file_name']}")
    summary={'total':len(entries),'counts':dict(counter),'oda_detected':str(oda) if oda else None,'out':str(a.out)}
    (a.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
