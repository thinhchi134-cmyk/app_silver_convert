"""Trích tiêu đề, nội dung và tên đính kèm từ Outlook MSG."""

from .base_reader import chunk


def read(path, ext, ocr):
    try:
        import extract_msg
    except ImportError:
        return [], None, "Cần extract-msg để đọc email Outlook.", "UNSUPPORTED", False
    with extract_msg.openMsg(str(path)) as message:
        subject = getattr(message, "subject", None)
        body = getattr(message, "body", None)
        attachments = [attachment.name for attachment in message.attachments if attachment.name]
    sections = [
        ("Tiêu đề email", subject),
        ("Nội dung email", body),
        ("Tên tệp đính kèm", "\n".join(attachments)),
    ]
    chunks = [chunk(index, value, label) for index, (label, value) in enumerate(
        ((label, value) for label, value in sections if value and value.strip()), 1
    )]
    return chunks, None, "Trích xuất email Outlook và danh sách đính kèm.", "PARTIAL" if chunks else "METADATA_ONLY", False
