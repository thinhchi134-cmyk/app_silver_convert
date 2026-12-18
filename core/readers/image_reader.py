#đọc tệp hình ảnh, trích xuất siêu dữ liệu về định dạng, kích thước và số khung. 
# Nếu có đối tượng OCR được cung cấp, cố gắng trích xuất văn bản từ hình ảnh.
#  Trả về danh sách các cụm văn bản (nếu có), metadata (None), thông tin chi tiết về hình ảnh và trạng thái xử lý.
import os


_LLM_FIXER = None
_LLM_FIXER_BROKEN = False


def _llm_fixer():
    """DiacriticFixer dùng chung trong tiến trình, bật bằng SILVER_OCR_LLM_DIACRITIC=1.

    Ollama tắt hoặc thiếu model thì bỏ luôn cho cả tiến trình, giữ nguyên chữ OCR.
    """
    global _LLM_FIXER, _LLM_FIXER_BROKEN
    if os.environ.get("SILVER_OCR_LLM_DIACRITIC") != "1" or _LLM_FIXER_BROKEN:
        return None
    if _LLM_FIXER is None:
        from pathlib import Path
        from core.ai.ocr_diacritic import DiacriticFixer
        audit = os.environ.get("SILVER_OCR_LLM_AUDIT")
        try:
            _LLM_FIXER = DiacriticFixer(
                os.environ.get("SILVER_OCR_LLM_MODEL") or "qwen3.5:4b",
                audit_path=Path(audit) if audit else None,
                limit=int(os.environ.get("SILVER_OCR_LLM_LIMIT") or 0),
            )
        except Exception:
            _LLM_FIXER_BROKEN = True
            return None
    return _LLM_FIXER


def read(path, ext, ocr):
    chunks = []
    from PIL import Image
    try:
        with Image.open(path) as im:
            size = im.size
            fmt = im.format or ext[1:].upper()
            frames = getattr(im, 'n_frames', 1)
    except Image.DecompressionBombError:
        import pyvips
        header = pyvips.Image.new_from_file(str(path), access='sequential')
        size = (header.width, header.height)
        fmt = ext[1:].upper()
        frames = header.get('n-pages') if header.get_typeof('n-pages') else 1
    detail = f'Image metadata: format={fmt}; width={size[0]}; height={size[1]}; frames={frames}.'
    if ocr is not None:
        try:
            chunks = ocr.image(path)
        except Exception as error:
            detail += f' OCR failed: {type(error).__name__}.'
        else:
            # Chữ EMF native là dữ liệu vector có sẵn, không phải OCR — bỏ qua lượt LLM.
            native_emf = bool(chunks) and chunks[0].get("provenance", {}).get("stage") == "emf_text"
            fixer = None if native_emf else _llm_fixer()
            if fixer:
                from core.ai.ocr_diacritic import fix_image
                try:
                    chunks, _ = fix_image(fixer, path, chunks)
                except Exception as error:
                    detail += f' LLM diacritic failed: {type(error).__name__}.'
            if chunks:
                if native_emf:
                    return chunks, None, detail + ' Native EMF text extracted. Graphics not interpreted.', 'PARTIAL', False
                return chunks, None, detail + ' OCR text needs review.', 'PARTIAL', False
            detail += ' No OCR text passed the confidence filter.'
    return [], None, detail, 'METADATA_ONLY', False
