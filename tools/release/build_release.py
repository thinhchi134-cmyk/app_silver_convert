"""Tạo bộ cài Silver Extract Windows x64 từ mã nguồn hiện tại."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PYTHON_DLLS = ("python.exe", "pythonw.exe", "python3.dll", "python312.dll",
               "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt")
DISTRIBUTIONS = set("""
    pyside6-essentials shiboken6 pillow pymupdf python-pptx python-docx openpyxl
    et-xmlfile pyarrow defusedxml py7zr rarfile numpy fonttools ezdxf resvg-py
    ifcopenshell shapely lark isodate python-dateutil six typing-extensions
    pyparsing multivolumefile brotli pycryptodomex inflate64 pybcj pyppmd
    backports-zstd psutil texttable pyvips pyvips-binary cffi pycparser
    xlsxwriter
""".split())


def source_files():
    paths = [ROOT / name for name in ("main.py", "README.md", "RESULTS.md", "UPLOAD_READY.md")]
    for directory in ("app", "core", "pipeline/silver_transfer", "schemas"):
        paths.extend(path for path in (ROOT / directory).rglob("*")
                     if path.is_file() and path.suffix in {".py", ".mjs", ".json", ".toml"})
    paths.extend((ROOT / "pipeline").glob("*.mjs"))
    paths.append(ROOT / "pipeline" / "pyproject.toml")
    return sorted(paths)


def source_digest(paths):
    digest = sha256()
    for path in [*paths, HERE / "Installer.cs", Path(__file__)]:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def write_payload(destination, paths, sites, node):
    base = Path(sys.base_prefix)
    prefix = Path("runtime/python")
    selected = {}
    for site in sites:
        for dist in distributions(path=[str(site.resolve(strict=True))]):
            name = re.sub(r"[-_.]+", "-", dist.metadata["Name"].lower())
            if name in DISTRIBUTIONS:
                selected[name] = dist
    missing = sorted(DISTRIBUTIONS - selected.keys())
    if missing:
        raise ValueError("Thiếu thư viện trong môi trường build: " + ", ".join(missing))
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT))
        for name in PYTHON_DLLS:
            archive.write(base / name, prefix / name)
        for name in ("DLLs", "Lib"):
            for path in (base / name).rglob("*"):
                relative = path.relative_to(base)
                if path.is_file() and not {"site-packages", "__pycache__", "test", "tests"}.intersection(relative.parts):
                    archive.write(path, prefix / relative)
        written = set()
        for dist in selected.values():
            for entry in dist.files or ():
                if entry in written or ".." in entry.parts or "__pycache__" in entry.parts:
                    continue
                if entry.parts[:2] == ("PySide6", "qml"):
                    continue
                path = dist.locate_file(entry)
                if path.is_file():
                    archive.write(path, prefix / "Lib/site-packages" / entry)
                    written.add(entry)
        archive.write(node, "runtime/node/node.exe")
        for name in ("LICENSE", "LICENSE.txt"):
            license_file = node.with_name(name)
            if license_file.is_file():
                archive.write(license_file, "runtime/node/" + name)


def build(destination, paths, digest, sites, node):
    destination.mkdir(parents=True, exist_ok=True)
    latest = destination / "latest.json"
    if latest.is_file():
        info = json.loads(latest.read_text(encoding="utf-8"))
        if info.get("source_sha256") == digest and (destination / info["installer"]).is_file():
            print(f"Ban hien tai: {destination / info['installer']}", flush=True)
            return
    version = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S") + "-" + digest[:8]
    filename = f"SilverExtract-Setup-{version}-win-x64.exe"
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    with TemporaryDirectory(prefix=".silver-build-", dir=destination) as temp:
        staging = Path(temp)
        payload = staging / "payload.zip"
        assembly = staging / "Version.cs"
        assembly.write_text(
            f'[assembly: System.Reflection.AssemblyInformationalVersion("{version}")]', encoding="ascii",
        )
        write_payload(payload, paths, sites, node)
        binary = staging / filename
        subprocess.run([
            str(compiler), "/nologo", "/target:winexe", "/platform:x64", f"/out:{binary}",
            f"/resource:{payload},SilverPayload", "/reference:System.Windows.Forms.dll",
            "/reference:System.IO.Compression.dll", "/reference:System.IO.Compression.FileSystem.dll",
            "/reference:Microsoft.CSharp.dll", str(HERE / "Installer.cs"), str(assembly),
        ], check=True)
        with binary.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
        binary.rename(destination / filename)
        manifest = staging / "latest.json"
        manifest.write_text(json.dumps({
            "version": version, "installer": filename, "sha256": checksum, "source_sha256": digest,
        }, indent=2) + "\n", encoding="utf-8")
        manifest.replace(latest)
    print(f"Da tao: {destination / filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "release")
    parser.add_argument("--site", type=Path, action="append", required=True)
    parser.add_argument("--watch", action="store_true", help="Tự tạo phiên bản mới khi mã nguồn thay đổi.")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        parser.error("Cần Windows và Python 3.12 x64.")
    node = shutil.which("node.exe")
    if not node:
        parser.error("Cần Node.js trên máy build.")
    previous = None
    while True:
        paths = source_files()
        digest = source_digest(paths)
        if digest != previous:
            build(args.out.resolve(), paths, digest, args.site, Path(node))
            previous = digest
        if not args.watch:
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
