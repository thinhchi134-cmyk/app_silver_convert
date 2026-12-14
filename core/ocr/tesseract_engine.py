"""Đọc các dòng chữ bằng Tesseract CLI và giữ tọa độ vùng chữ."""

import csv
from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def find_tesseract():
    executable = shutil.which("tesseract")
    if executable:
        return Path(executable).resolve()
    for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        directory = os.environ.get(variable)
        if directory:
            path = Path(directory) / "Tesseract-OCR" / "tesseract.exe"
            if path.is_file():
                return path.resolve()
    return None


class TesseractReader:
    minimum = 0.65

    def __init__(self, executable, languages="vie+eng"):
        self.executable = str(Path(executable).resolve(strict=True))
        self.languages = languages
        self.name = f"tesseract/{languages}"
        available = self.command("--list-langs").stdout.splitlines()
        missing = set(languages.split("+")) - set(available)
        if missing:
            raise ValueError(f"Tesseract thiếu bộ ngôn ngữ: {', '.join(sorted(missing))}")

    def command(self, *args):
        return subprocess.run(
            [self.executable, *args], capture_output=True, encoding="utf-8",
            errors="replace", check=True, timeout=60,
        )

    def read(self, image, *, psm=3, languages=None, minimum=None):
        from core.ocr.ocr_router import Reading

        with TemporaryDirectory() as directory:
            path = Path(directory) / "tile.png"
            image.save(path)
            result = self.command(str(path), "stdout", "-l", languages or self.languages, "--psm", str(psm), "tsv")

        lines = {}
        for row in csv.DictReader(StringIO(result.stdout), delimiter="\t", quoting=csv.QUOTE_NONE):
            text = (row.get("text") or "").strip()
            if row.get("level") != "5" or not text:
                continue
            confidence = float(row["conf"]) / 100
            if not (self.minimum if minimum is None else minimum) <= confidence <= 1:
                continue
            left, top, width, height = (int(row[key]) for key in ("left", "top", "width", "height"))
            key = tuple(row[field] for field in ("page_num", "block_num", "par_num", "line_num"))
            lines.setdefault(key, []).append((text, confidence, left, top, left + width, top + height))
        for words in lines.values():
            yield Reading(
                " ".join(word[0] for word in words),
                sum(word[1] for word in words) / len(words),
                (min(word[2] for word in words), min(word[3] for word in words),
                 max(word[4] for word in words), max(word[5] for word in words)),
            )
