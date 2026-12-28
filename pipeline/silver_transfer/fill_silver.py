"""Copy-and-fill an existing Silver JSONL template without modifying raw files or template.
Run from project root. Requires Python 3.10+. Optional packages in requirements.txt.
"""
import argparse
import hashlib
import os
import json
import re
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath
from .chunking import split_chunks
from core.processing.filename_normalizer import clean_filename
from core.ai.llm_policy import llm_enabled
from core.processing.metadata_extractor import source_hash
from core.readers.file_type_detector import detect_extension
from core.readers.registry import IMAGE, SUPPORTED, extract
from core.source.local_client import file_index, resolve_file
from core.source.exclusions import excluded_path, excluded_record
from core.processing.pause import PAUSED_EXIT_CODE
from core.processing.record_progress import emit_record

VERSION = 'safe-silver-filler-1.2'


def template_records(path):
    with path.open(encoding='utf-8-sig') as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(f'Invalid template JSON at line {number}: {error}') from error
            if not isinstance(record, dict):
                raise RuntimeError(f'Expected object at line {number}')
            yield number, record

# Xác định các dòng cần xử lý như ảnh dựa trên phần mở rộng của tệp.
def ocr_image_records(template, root, by_name, by_relative):
    image_extensions = IMAGE | {'.jfif'}
    image_rows = set()
    for number, record in template_records(template):
        if excluded_record(record):
            continue
        path, _ = resolve_file(record, root, by_name, by_relative)
        name = record.get('file_name') or PureWindowsPath(record.get('file_path') or '').name
        suffix = Path(clean_filename(path.name if path else name)).suffix
        if suffix.casefold() in image_extensions:
            image_rows.add(number)
    return image_rows


def _pdf_all_native_text(path) -> bool:
    """True khi MỌI trang PDF có lớp text dùng được (>= 40 ký tự).

    PDF như vậy không cần VLM: prompt #7 yêu cầu giữ nguyên đường đọc cũ
    (chất lượng/cấu trúc output legacy) cho PDF native hoàn toàn.
    """
    try:
        import pymupdf
        doc = pymupdf.open(path)
        try:
            return len(doc) > 0 and all(
                len(page.get_text("text").strip()) >= 40 for page in doc)
        finally:
            doc.close()
    except Exception:
        return False


def main(argv=None):
    from .ocr import add_arguments, open_ocr, validate_arguments

    ap=argparse.ArgumentParser(description='Fill COPY of Silver template JSONL using local raw files')
    ap.add_argument('--raw-root',required=True,type=Path,help='root folder containing raw project files')
    ap.add_argument('--template',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--force-output',action='store_true',help='explicitly allow replacing output, never template')
    ap.add_argument('--verify-hash',action='store_true',help='compute SHA256 to warn about source mismatch (slower)')
    ap.add_argument("--pause-file", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--reuse-base", type=Path, help=argparse.SUPPRESS)
    ap.add_argument('--oda-path', type=Path, help='ODA File Converter for DWG members inside archives')
    ap.add_argument('--archive-temp-dir', type=Path, help='Parent directory for temporary archive extraction')
    ap.add_argument("--image-captions", action="store_true")
    ap.add_argument("--image-uploaded-at", help=argparse.SUPPRESS)
    ap.add_argument("--pdf-semantic", action="store_true",
                    help="Đọc trang scan của PDF bằng pipeline VLM semantic; "
                         "trang native text giữ nguyên đường đọc cũ")
    ap.add_argument("--pdf-semantic-mode", default="BALANCED",
                    choices=("FAST", "BALANCED", "HIGH_ACCURACY"))
    ap.add_argument("--pdf-semantic-model", default="qwen3.5:4b")
    ap.add_argument("--pdf-verifier-model", default="qwen3.5:9b")
    ap.add_argument("--pdf-no-verify", action="store_true")
    ap.add_argument("--pdf-retry-failed", action="store_true",
                    help="Chạy lại trang PDF scan FAILED/PARTIAL khi resume.")
    ap.add_argument("--pdf-ocr-fallback", action="store_true",
                    help="Tùy chọn: fallback OCR cũ khi PDF semantic FAILED hoàn toàn "
                         "(mặc định TẮT — PDF scan không tự động OCR).")
    ap.add_argument("--pdf-adaptive", action="store_true",
                    help="Trích xuất PDF thích ứng nhẹ (deterministic, offline, không VLM): "
                          "routing từng trang (native/OCR/hybrid/vector/blank), FULL extraction "
                          "cho tài liệu ngắn, SEMANTIC extractive cho tài liệu dài")
    ap.add_argument("--word-adaptive", action="store_true",
                    help="Trích xuất Word (.docx/.docm/.doc) thích ứng nhẹ (deterministic, offline): "
                          "cấu trúc theo thứ tự tài liệu (đoạn, bảng, ảnh/OCR, textbox, chú thích, "
                          "header/footer), FULL extraction cho tài liệu nhỏ, "
                          "SEMANTIC extractive cho tài liệu lớn")
    ap.add_argument("--ppt-adaptive", action="store_true",
                    help="Trích xuất PowerPoint (.pptx/.pptm/.ppsx/.ppt) thích ứng nhẹ (deterministic, offline): "
                           "cấu trúc theo từng slide (tiêu đề, chữ, bảng, biểu đồ, nhóm hình, ảnh/OCR, SmartArt, "
                           "ghi chú diễn giả), FULL extraction cho tài liệu nhỏ, profile thành phần quá lớn, "
                           "SEMANTIC extractive theo slide cho deck dài")
    ap.add_argument("--text-adaptive", action="store_true",
                    help="Trích xuất Text/Diagnostic (.txt .log .slog .tlog .err .wrn .lst) thích ứng nhẹ "
                           "(deterministic, offline, không OCR/LLM): FULL extraction giữ nguyên văn cho "
                           "nội dung ngắn (≤30000 ký tự đã giải mã), PROFILE có chọn lọc cho nội dung dài "
                           "(event/log, chẩn đoán, bảng, tham số, trạng thái, stack trace)")
    ap.add_argument("--structured-adaptive", action="store_true",
                    help="Trích xuất Structured/Code/Markup/Config (.json .jsonl .xml .yaml .toml .ini .sql "
                           ".html .css .py .js .ts .c .cpp .cs .java .go .rs .php .sh .bat .ps1 .vbs .m ...) "
                           "thích ứng nhẹ (deterministic, offline, không thực thi code/SQL, không tải tài nguyên "
                           "ngoài): FULL extraction cho tệp ngắn (≤30000 ký tự), profile thành phần quá lớn, "
                           "SEMANTIC extractive cho tệp dài; che giá trị nhạy cảm trước khi ghi")
    add_arguments(ap)
    ap.set_defaults(ocr=None)
    args=ap.parse_args(argv)
    if args.pdf_semantic and args.pdf_adaptive:
        ap.error("Cannot combine --pdf-semantic and --pdf-adaptive")
    if not llm_enabled():
        args.pdf_semantic = False
    metadata_images = args.image_captions and not llm_enabled()
    pdf_semantic_config = None
    if args.pdf_semantic:
        from .pdf_semantic import config as pdf_cfg
        pdf_semantic_config = pdf_cfg.PdfSemanticConfig(
            mode=args.pdf_semantic_mode, primary_model=args.pdf_semantic_model,
            verifier_model=args.pdf_verifier_model,
            use_embeddings=False,
            # --pdf-no-verify phải thực sự chạm vào pipeline (prompt #14):
            verify_critical=False if args.pdf_no_verify else None,
            retry_failed=args.pdf_retry_failed,
            pause_file=args.pause_file,
        )
        if args.image_captions:
            ap.error("Cannot combine pdf-semantic and image captions")
        if os.environ.get("SILVER_PROGRESS") == "1":
            def _pdf_progress(**event):
                print("SILVER_PROGRESS " + json.dumps(
                    {"event": "pdf_semantic", **event}, ensure_ascii=False), flush=True)
            pdf_semantic_config.progress = _pdf_progress
    if not args.image_captions and args.ocr is None:
        args.ocr = "tesseract"
    validate_arguments(ap, args)
    if args.image_captions and not metadata_images:
        if args.ocr:
            ap.error("Cannot combine image captions and OCR")
        from .semantic_images import Encoders, fill_image, RENDERER
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        encoder = Encoders("auto")
    root=args.raw_root.resolve(); tmpl=args.template.resolve(); out=args.output.resolve()
    if not root.is_dir() or not tmpl.is_file(): ap.error('raw-root must be a folder and template must exist')
    if out == tmpl: ap.error('Refusing to overwrite template')
    if out.exists() and not args.force_output: ap.error('Output exists. Use a NEW filename or --force-output')
    if root in out.parents: ap.error('Output must not be inside raw-root')
    saved = {}
    if args.reuse_base:
        for _, record in template_records(args.reuse_base):
            key = record["document_id"], record["version_id"]
            saved[key] = record
    by_name,by_relative=file_index(root)
    image_rows = ocr_image_records(tmpl, root, by_name, by_relative) if args.ocr else set()
    images_done = 0
    if args.ocr:
        engine = args.ocr if args.ocr == 'google' else f'{args.ocr} ({args.ocr_device})'
        print(f'OCR ảnh 0/{len(image_rows)} | đang khởi tạo {engine}', flush=True)
    ocr = open_ocr(
        args.ocr, args.ocr_min_confidence, args.ocr_device,
        tesseract_path=args.tesseract_path, tesseract_languages=args.tesseract_languages,
    ) if args.ocr else None
    out.parent.mkdir(parents=True,exist_ok=True)
    counts=Counter(); example=[]
    profile = VERSION + '|metadata-and-text|no-caption'
    if metadata_images:
        profile = VERSION + "|image-metadata-only"
    elif args.image_captions:
        profile = VERSION + "|" + RENDERER
    if ocr:
        profile += f'|ocr={args.ocr}|device={args.ocr_device}|confidence={args.ocr_min_confidence}'
    cfg=hashlib.sha256(profile.encode()).hexdigest()
    report_progress = os.environ.get("SILVER_PROGRESS") == "1"
    structured_exts = frozenset()
    if args.structured_adaptive:
        try:
            from .structured_adaptive import STRUCTURED_EXTS as structured_exts
        except ImportError as error:
            print(f"Cảnh báo: không import được structured_adaptive ({error}) — "
                  "bỏ qua nhánh trích xuất structured/code/markup/config", file=sys.stderr)
    if args.pdf_adaptive:
        def _adaptive_progress(**event):
            print("SILVER_PROGRESS " + json.dumps(
                {"event": "pdf_adaptive", **event}, ensure_ascii=False), flush=True)
    if args.word_adaptive:
        def _word_progress(**event):
            print("SILVER_PROGRESS " + json.dumps(
                {"event": "word_adaptive", **event}, ensure_ascii=False), flush=True)
    if args.ppt_adaptive:
        def _ppt_progress(**event):
            print("SILVER_PROGRESS " + json.dumps(
                {"event": "pptx_adaptive", **event}, ensure_ascii=False), flush=True)
    if args.text_adaptive:
        def _text_progress(**event):
            print("SILVER_PROGRESS " + json.dumps(
                {"event": "text_adaptive", **event}, ensure_ascii=False), flush=True)
    if args.structured_adaptive:
        def _structured_progress(**event):
            print("SILVER_PROGRESS " + json.dumps(
                {"event": "structured_adaptive", **event}, ensure_ascii=False), flush=True)
    with out.open('x' if not args.force_output else 'w',encoding='utf-8') as dest:
        if report_progress:
            print("SILVER_PROGRESS " + json.dumps({"event": "writing", "path": str(out)}), flush=True)
        for num,r in template_records(tmpl):
            if excluded_record(r):
                if report_progress:
                    print('SILVER_PROGRESS {"event":"file_done"}', flush=True)
                continue
            previous = saved.get((r["document_id"], r["version_id"]))
            if metadata_images:
                previous = None
            elif args.image_captions and previous and (previous.get("tools") or {}).get("description") != RENDERER:
                previous = None
            if previous is not None:
                dest.write(json.dumps(previous, ensure_ascii=False) + "\n")
                counts[previous["status"]] += 1
                if num in image_rows:
                    images_done += 1
                if report_progress:
                    dest.flush()
                    emit_record("record_written", previous, path=out)
                    print('SILVER_PROGRESS {"event":"file_done"}', flush=True)
                if args.pause_file and args.pause_file.is_file():
                    raise SystemExit(PAUSED_EXIT_CODE)
                continue
            p,error=resolve_file(r,root,by_name,by_relative)
            if p and excluded_path(str(p)):
                if report_progress:
                    print('SILVER_PROGRESS {"event":"file_done"}', flush=True)
                continue
            if p is None and error and error.startswith("raw file not found"):
                # Không đối chiếu được tệp trong thư mục nguồn: bỏ qua im lặng, không ghi không báo cáo.
                counts["not_found_skipped"] += 1
                if args.pause_file and args.pause_file.is_file():
                    raise SystemExit(PAUSED_EXIT_CODE)
                continue
            if report_progress:
                name = r.get("file_name") or r.get("file_path")
                folder = str(p.parent) if p else None
                print("SILVER_PROGRESS " + json.dumps({
                    "event": "file_start", "name": name, "folder": folder,
                }), flush=True)
            status='MISSING'
            excel_processing = None
            adaptive_processing = None
            detail=''
            if error:
                detail=error
                if error.startswith('ambiguous'): status='AMBIGUOUS'
            else:
                try:
                    expected=str(r.get('content_hash') or '')
                    if args.verify_hash and re.fullmatch(r'[a-fA-F0-9]{64}', expected) and source_hash(p) != expected.lower():
                        status='HASH_MISMATCH'
                        detail='Raw file SHA256 does not match template. Skipped extraction to avoid mixing versions.'
                    elif metadata_images:
                        status = "METADATA_ONLY"
                        detail = "LLM/VLM đang tắt."
                        r.update(chunks=[], page_count=None, content_complete=False)
                    elif args.image_captions:
                        if args.image_uploaded_at and not r.get("uploaded_at") and not (
                                isinstance(r.get("metadata"), dict) and r["metadata"].get("uploaded_at")):
                            r.update(uploaded_at=args.image_uploaded_at, uploaded_at_source="server_override")
                        fill_image(r, p, root, encoder)
                        status = "SUCCESS"
                        detail = "Mô tả ảnh cần xem lại." if r["requires_review"] else "Mô tả ảnh."
                    elif args.pdf_adaptive and (extension := detect_extension(p)) == '.pdf':
                        # PDF thích ứng nhẹ: cùng hợp đồng extract() với reader cũ,
                        # dùng lại instance OCR đã mở và pause/progress convention sẵn có.
                        from .pdf_adaptive import PausedAdaptive, fill_pdf_record
                        try:
                            adaptive = fill_pdf_record(
                                r, p, ocr, pause_file=args.pause_file,
                                progress=_adaptive_progress if report_progress else None)
                        except PausedAdaptive as paused:
                            partial = paused.result
                            r['chunks'] = split_chunks(partial.chunks)
                            r['page_count'] = partial.page_count
                            r['content_complete'] = False
                            r['status'] = 'PAUSED'
                            r['detail'] = f"Tạm dừng sau một số trang; chạy lại để hoàn tất. {partial.detail}"
                            counts['PAUSED'] += 1
                            dest.write(json.dumps(r, ensure_ascii=False) + '\n')
                            dest.flush()
                            if report_progress:
                                emit_record("record_written", r, path=out)
                            raise SystemExit(PAUSED_EXIT_CODE)
                        adaptive_processing = adaptive.processing
                        chunks = adaptive.chunks
                        pages = adaptive.page_count
                        detail = adaptive.detail
                        status = adaptive.status
                        complete = adaptive.complete
                        r['chunks'] = split_chunks(chunks)
                        r['page_count'] = pages
                        r['content_complete'] = complete
                    elif args.word_adaptive and (extension := detect_extension(p)) in ('.docx', '.docm', '.doc'):
                        # Word thích ứng nhẹ: cùng hợp đồng fill_pdf_record —
                        # dùng lại instance OCR đã mở và pause/progress convention.
                        from .word_adaptive import PausedWord, fill_word_record
                        try:
                            word_result = fill_word_record(
                                r, p, ocr, pause_file=args.pause_file,
                                progress=_word_progress if report_progress else None)
                        except PausedWord as paused:
                            partial = paused.result
                            r['chunks'] = split_chunks(partial.chunks)
                            r['page_count'] = partial.page_count
                            r['content_complete'] = False
                            r['status'] = 'PAUSED'
                            r['detail'] = f"Tạm dừng giữa tài liệu; chạy lại để hoàn tất. {partial.detail}"
                            counts['PAUSED'] += 1
                            dest.write(json.dumps(r, ensure_ascii=False) + '\n')
                            dest.flush()
                            if report_progress:
                                emit_record("record_written", r, path=out)
                            raise SystemExit(PAUSED_EXIT_CODE)
                        adaptive_processing = word_result.processing
                        chunks = word_result.chunks
                        pages = word_result.page_count
                        detail = word_result.detail
                        status = word_result.status
                        complete = word_result.complete
                        r['chunks'] = split_chunks(chunks)
                        r['page_count'] = pages
                        r['content_complete'] = complete
                    elif args.ppt_adaptive and (extension := detect_extension(p)) in ('.pptx', '.pptm', '.ppsx', '.ppt'):
                        # PowerPoint thích ứng nhẹ: cùng hợp đồng fill_word_record —
                        # dùng lại instance OCR đã mở và pause/progress convention.
                        from .pptx_adaptive import PausedPpt, fill_ppt_record
                        try:
                            ppt_result = fill_ppt_record(
                                r, p, ocr, pause_file=args.pause_file,
                                progress=_ppt_progress if report_progress else None)
                        except PausedPpt as paused:
                            partial = paused.result
                            r['chunks'] = split_chunks(partial.chunks)
                            r['page_count'] = partial.page_count
                            r['content_complete'] = False
                            r['status'] = 'PAUSED'
                            r['detail'] = f"Tạm dừng giữa tài liệu; chạy lại để hoàn tất. {partial.detail}"
                            counts['PAUSED'] += 1
                            dest.write(json.dumps(r, ensure_ascii=False) + '\n')
                            dest.flush()
                            if report_progress:
                                emit_record("record_written", r, path=out)
                            raise SystemExit(PAUSED_EXIT_CODE)
                        adaptive_processing = ppt_result.processing
                        chunks = ppt_result.chunks
                        pages = ppt_result.page_count
                        detail = ppt_result.detail
                        status = ppt_result.status
                        complete = ppt_result.complete
                        r['chunks'] = split_chunks(chunks)
                        r['page_count'] = pages
                        r['content_complete'] = complete
                    elif args.text_adaptive and (extension := detect_extension(p)) in (
                            '.txt', '.log', '.slog', '.tlog', '.err', '.wrn', '.lst'):
                        # Text/Diagnostic thích ứng nhẹ: deterministic streaming,
                        # không OCR, không LLM; dùng lại pause/progress convention.
                        from .text_adaptive import PausedText, fill_text_record
                        try:
                            text_result = fill_text_record(
                                r, p, pause_file=args.pause_file,
                                progress=_text_progress if report_progress else None)
                        except PausedText as paused:
                            partial = paused.result
                            r['chunks'] = split_chunks(partial.chunks)
                            r['page_count'] = partial.page_count
                            r['content_complete'] = False
                            r['status'] = 'PAUSED'
                            r['detail'] = f"Tạm dừng giữa tài liệu; chạy lại để hoàn tất. {partial.detail}"
                            counts['PAUSED'] += 1
                            dest.write(json.dumps(r, ensure_ascii=False) + '\n')
                            dest.flush()
                            if report_progress:
                                emit_record("record_written", r, path=out)
                            raise SystemExit(PAUSED_EXIT_CODE)
                        adaptive_processing = text_result.processing
                        chunks = text_result.chunks
                        pages = text_result.page_count
                        detail = text_result.detail
                        status = text_result.status
                        complete = text_result.complete
                        r['chunks'] = split_chunks(chunks)
                        r['page_count'] = pages
                        r['content_complete'] = complete
                    elif args.structured_adaptive and (extension := detect_extension(p)) in structured_exts:
                        # Structured/Code/Markup/Config thích ứng nhẹ: deterministic,
                        # offline, không thực thi code/SQL; che giá trị nhạy cảm trước
                        # khi ghi; pause/progress theo convention các nhánh adaptive.
                        from .structured_adaptive import PausedStructured, fill_structured_record
                        try:
                            structured_result = fill_structured_record(
                                r, p, pause_file=args.pause_file,
                                progress=_structured_progress if report_progress else None)
                        except PausedStructured as paused:
                            partial = paused.result
                            r['chunks'] = split_chunks(partial.chunks)
                            r['page_count'] = partial.page_count
                            r['content_complete'] = False
                            r['status'] = 'PAUSED'
                            r['detail'] = f"Tạm dừng giữa tài liệu; chạy lại để hoàn tất. {partial.detail}"
                            counts['PAUSED'] += 1
                            dest.write(json.dumps(r, ensure_ascii=False) + '\n')
                            dest.flush()
                            if report_progress:
                                emit_record("record_written", r, path=out)
                            raise SystemExit(PAUSED_EXIT_CODE)
                        adaptive_processing = structured_result.processing
                        chunks = structured_result.chunks
                        pages = structured_result.page_count
                        detail = structured_result.detail
                        status = structured_result.status
                        complete = structured_result.complete
                        r['chunks'] = split_chunks(chunks)
                        r['page_count'] = pages
                        r['content_complete'] = complete
                    elif args.pdf_semantic and (extension := detect_extension(p)) == '.pdf' \
                            and not _pdf_all_native_text(p):
                        # Trang scan đi qua PDF Semantic Extraction; trang native
                        # text vẫn dùng bộ đọc cũ bên trong pipeline (không OCR hai lần).
                        # PDF toàn native text bỏ hẳn đường semantic (prompt #7):
                        # nhánh legacy bên dưới giữ nguyên chất/cấu trúc output cũ.
                        from .pdf_semantic.fill_adapter import fill_pdf_record
                        from .pdf_semantic.checkpoint import PausedSignal
                        try:
                            chunks,pages,detail,status,complete=fill_pdf_record(
                                r, p, pdf_semantic_config, root=root,
                                folder_hint=os.environ.get("SILVER_PDF_FOLDER_HINT", ""))
                        except PausedSignal as sig:
                            # Tạm dừng giữa file: ghi record PAUSED một phần nếu
                            # kịp tổng hợp, rồi thoát theo quy ước exit code batch.
                            partial = sig.result
                            if partial is not None:
                                r['chunks']=split_chunks(partial.chunks)
                                r['page_count']=partial.page_count
                                r['content_complete']=False
                                r['description']=partial.description
                                r['requires_review']=True
                                r['status']='PAUSED'
                                r['detail']=f"Tạm dừng; checkpoint đã lưu để tiếp tục. {partial.detail}"
                                counts['PAUSED'] += 1
                                dest.write(json.dumps(r,ensure_ascii=False)+'\n')
                                dest.flush()
                                if report_progress:
                                    emit_record("record_written", r, path=out)
                            raise SystemExit(PAUSED_EXIT_CODE)
                        if status == "FAILED" and ocr is not None and args.pdf_ocr_fallback:
                            # Fallback legacy CHỈ khi người dùng bật --pdf-ocr-fallback
                            # (prompt #7): không bao giờ tự động OCR thay VLM.
                            fb=extract(p, ocr, detected_extension=extension)
                            if fb[3] in ("SUCCESS", "PARTIAL"):
                                chunks,pages,_,status,complete=fb
                                detail=f"VLM semantic không khả dụng; đã fallback OCR cũ. {fb[2]}"
                        r['chunks']=split_chunks(chunks)
                        r['page_count']=pages
                        r['content_complete']=complete
                    elif (extension := detect_extension(p)) not in SUPPORTED and not (
                        (ocr and extension == '.jfif') or (extension == '.dwg' and extension != p.suffix.casefold())
                    ):
                        status='UNSUPPORTED'
                        detail = (
                            f'No parser registered for extension {p.suffix}. Raw file remains searchable by filename/metadata only.'
                            if p.suffix else 'Tệp không có đuôi và chưa nhận diện được định dạng từ header.'
                        )
                    else:
                        archive_progress = None
                        if extension in {'.zip', '.rar', '.7z'} and p.suffix.casefold() == extension:
                            archive_progress = {"archives": {}, "files": {}, "sha256": source_hash(p)}
                        from core.readers import structural_model_reader
                        if extension in structural_model_reader.EXTENSIONS:
                            adaptive_processing = structural_model_reader.parser_metadata(profile)
                        if extension in {'.xlsx', '.xlsm', '.csv', '.tsv'}:
                            from core.readers.excel_reader import parser_metadata
                            excel_processing = parser_metadata(profile, extension)
                        chunks,pages,detail,status,complete=extract(
                            p, ocr, oda_path=args.oda_path, archive_temp_dir=args.archive_temp_dir,
                            archive_progress=archive_progress, detected_extension=extension,
                        )
                        if extension == '.xls' and status in {'SUCCESS', 'PARTIAL', 'METADATA_ONLY'}:
                            from core.readers.excel_reader import parser_metadata
                            excel_processing = parser_metadata(profile + '|xls-libreoffice')
                            excel_processing['parser_name'] = 'libreoffice+openpyxl-semantic'
                        if extension != Path(clean_filename(p.name)).suffix.casefold():
                            detail = f"Nhận diện {extension[1:].upper()} từ header. {detail}"
                        if archive_progress is not None and status == "PARTIAL":
                            r["archive_progress"] = archive_progress
                        r['chunks']=split_chunks(chunks)
                        r['page_count']=pages
                        r['content_complete']=complete
                except Exception as e:
                    status='FAILED'
                    detail=f'{type(e).__name__}: {str(e)[:300]}'
            r['status']=status
            r['processing']={'parser_name':VERSION if status not in {'MISSING','AMBIGUOUS','UNSUPPORTED'} else 'not_processed',
                             'parser_version':VERSION,'config_hash':cfg}
            if excel_processing:
                r['processing'] = excel_processing
            elif adaptive_processing:
                r['processing'] = adaptive_processing
            r['detail']=detail
            # Giữ nguyên các trường nguồn và mã định danh đã có.
            try:
                dest.write(json.dumps(r,ensure_ascii=False)+'\n')
                if report_progress or ocr:
                    dest.flush()
            except OSError as error:
                emit_record("record_error", r, path=out, stage="Ghi JSONL", detail=str(error))
                raise
            if report_progress:
                emit_record("record_written", r, path=out)
                print('SILVER_PROGRESS {"event":"file_done"}', flush=True)
            if ocr:
                if num in image_rows:
                    images_done += 1
                    chunk_count = len(r.get('chunks') or []) if status == 'PARTIAL' else 0
                    print(f'OCR ảnh {images_done}/{len(image_rows)} | {status} | '
                          f'{chunk_count} đoạn OCR | {r.get("file_name") or r.get("file_path")}', flush=True)
            counts[status]+=1
            if len(example)<8 and status in {'MISSING','AMBIGUOUS','FAILED','HASH_MISMATCH'}:
                example.append((r.get('file_name'),status,detail))
            if args.pause_file and args.pause_file.is_file():
                raise SystemExit(PAUSED_EXIT_CODE)
    print(f'Input template: {tmpl}\nRaw folder: {root}\nNew output: {out}')
    print('Results:',dict(counts))
    for name,state,note in example: print('  ',state,name, note)
    print('Original template and all raw files were not modified.')

if __name__=='__main__': main()
