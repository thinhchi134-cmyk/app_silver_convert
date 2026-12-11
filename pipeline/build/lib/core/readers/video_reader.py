"""Đọc metadata luồng video từ ffprobe."""

import json
import shutil
import subprocess

from .base_reader import chunk


def read(path, ext, ocr):
    probe = shutil.which("ffprobe")
    if not probe:
        return [], None, "Cần ffprobe trong PATH để đọc metadata MP4.", "UNSUPPORTED", False
    result = subprocess.run(
        [probe, "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
         "-show_entries", "format=duration:stream=codec_type,codec_name,width,height:stream_tags=language",
         "-of", "json", "-i", str(path.resolve())],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60, check=True,
    )
    data = json.loads(result.stdout)
    lines = []
    duration = data.get("format", {}).get("duration")
    if duration:
        lines.append(f"Thời lượng: {duration} giây")
    for stream in data.get("streams", []):
        parts = [stream.get("codec_type"), stream.get("codec_name"), stream.get("tags", {}).get("language")]
        if stream.get("width") and stream.get("height"):
            parts.append(f"{stream['width']}×{stream['height']}")
        lines.append(" · ".join(str(part) for part in parts if part))
    chunks = [chunk(1, "\n".join(lines), "Thông tin video MP4")] if lines else []
    return chunks, None, "Đã đọc metadata container và các luồng MP4.", "PARTIAL" if chunks else "METADATA_ONLY", False
