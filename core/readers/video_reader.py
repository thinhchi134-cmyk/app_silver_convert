"""Extract searchable container and stream metadata from MOV/MP4 files."""

import json
import os
from pathlib import Path
import shutil
import subprocess

from .base_reader import chunk


def _find_ffprobe():
    configured = os.environ.get("SILVER_FFPROBE", "").strip().strip('"')
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(configured)
        if found:
            return found

    found = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    if found:
        return found

    roots = [
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramFiles(x86)"),
        os.environ.get("LOCALAPPDATA"),
    ]
    candidates = []
    for root in filter(None, roots):
        base = Path(root)
        candidates.extend((
            base / "FFmpeg" / "bin" / "ffprobe.exe",
            base / "ffmpeg" / "bin" / "ffprobe.exe",
            base / "Programs" / "ffmpeg" / "bin" / "ffprobe.exe",
        ))
    return next((str(path) for path in candidates if path.is_file()), None)


def _base_metadata(path, ext):
    try:
        size = path.stat().st_size
    except OSError:
        size = None
    size_text = f"{size} byte" if size is not None else "không đọc được dung lượng"
    return f"Tệp video {path.name}; định dạng {ext.lstrip('.').upper()}; kích thước {size_text}."


def _tag_lines(tags):
    labels = {
        "title": "Tiêu đề", "comment": "Ghi chú", "description": "Mô tả",
        "creation_time": "Thời điểm tạo", "artist": "Tác giả", "album": "Album",
    }
    lines = []
    for key, label in labels.items():
        value = tags.get(key)
        if isinstance(value, str) and value.strip():
            lines.append(f"{label}: {' '.join(value.split())[:300]}")
    return lines


def _duration(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if seconds < 0:
        return None
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{secs:02} ({seconds:.2f} giây)"


def read(path, ext, ocr):
    base = _base_metadata(path, ext)
    try:
        size = path.stat().st_size
    except OSError as error:
        return [chunk(1, base, "Metadata video")], None, f"Không đọc được tệp nguồn: {error}", "FAILED", False
    if size == 0:
        detail = "Tệp video rỗng, kích thước 0 byte; không có metadata luồng để trích xuất."
        return [chunk(1, base, "Metadata video")], None, detail, "METADATA_ONLY", False

    probe = _find_ffprobe()
    if not probe:
        detail = (
            "Chưa tìm thấy ffprobe. Đã ghi metadata cơ bản; cài FFmpeg hoặc đặt "
            "SILVER_FFPROBE trỏ tới ffprobe.exe để đọc codec, thời lượng và luồng."
        )
        return [chunk(1, base, "Metadata video")], None, detail, "METADATA_ONLY", False

    command = [
        probe, "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
        "-show_entries",
        "format=format_name,duration,size,bit_rate:format_tags=title,comment,description,creation_time,artist,album:"
        "stream=codec_type,codec_name,width,height,avg_frame_rate,sample_rate,channels:stream_tags=language,title",
        "-of", "json", "-i", str(path.resolve()),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, encoding="utf-8", errors="replace",
            timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        detail = f"Không chạy được ffprobe: {type(error).__name__}: {error}"
        return [chunk(1, base, "Metadata video")], None, detail, "METADATA_ONLY", False

    if result.returncode != 0:
        reason = " ".join((result.stderr or "").split())[:600]
        detail = f"ffprobe không đọc được container video (mã {result.returncode}). {reason}"
        return [chunk(1, base, "Metadata video")], None, detail, "METADATA_ONLY", False
    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError) as error:
        detail = f"ffprobe trả metadata không hợp lệ: {type(error).__name__}."
        return [chunk(1, base, "Metadata video")], None, detail, "METADATA_ONLY", False

    fmt = data.get("format") or {}
    lines = [base]
    if fmt.get("format_name"):
        lines.append(f"Container: {fmt['format_name']}")
    duration = _duration(fmt.get("duration"))
    if duration:
        lines.append(f"Thời lượng: {duration}")
    if fmt.get("bit_rate"):
        lines.append(f"Bitrate tổng: {fmt['bit_rate']} bit/giây")
    lines.extend(_tag_lines(fmt.get("tags") or {}))

    for number, stream in enumerate(data.get("streams") or (), 1):
        kind = stream.get("codec_type") or "luồng"
        parts = [f"Luồng {number} ({kind})"]
        if stream.get("codec_name"):
            parts.append(f"codec {stream['codec_name']}")
        if stream.get("width") and stream.get("height"):
            parts.append(f"{stream['width']}×{stream['height']} px")
        if stream.get("avg_frame_rate") and stream["avg_frame_rate"] != "0/0":
            parts.append(f"{stream['avg_frame_rate']} fps")
        if stream.get("sample_rate"):
            parts.append(f"{stream['sample_rate']} Hz")
        if stream.get("channels"):
            parts.append(f"{stream['channels']} kênh")
        tags = stream.get("tags") or {}
        if tags.get("language"):
            parts.append(f"ngôn ngữ {tags['language']}")
        if tags.get("title"):
            parts.append(f"nhãn {str(tags['title'])[:200]}")
        lines.append(" · ".join(parts))

    content = "\n".join(lines)[:6000]
    detail = "Đã đọc metadata container, nhãn tệp và các luồng audio/video; không trích lời nói trong video."
    status = "PARTIAL" if len(lines) > 1 else "METADATA_ONLY"
    if status == "METADATA_ONLY":
        detail = "ffprobe mở được tệp nhưng không tìm thấy metadata luồng hữu ích."
    return [chunk(1, content, f"Metadata video {ext.lstrip('.').upper()}")], None, detail, status, False
