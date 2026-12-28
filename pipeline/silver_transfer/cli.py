"""Single entry point for the Silver Transfer tools."""

import argparse
import json
import os
from importlib import import_module
from pathlib import Path
import sys

# những file có trong luồn xử lý `run` của Silver Transfer. Mỗi lệnh con được ánh xạ tới một mô-đun Python và một mô tả ngắn gọn.
COMMANDS = {
    "images": ("semantic_images", "Describe, embed and search images without OCR"),
    "pdf-semantic": ("pdf_semantic.pipeline",
                     "Semantic extraction of scanned PDFs with a local VLM"),
    "fill": ("fill_silver", "Fill a Silver JSONL template from raw files"),
    "finalize": ("silver_finalize", "Audit Silver and export tables to Parquet"),
    "index": ("search_silver", "Build or query keyword and image indexes"),
    "recover": ("recover_unsupported", "Classify unsupported Silver records"),
    "recover-exotic": ("recover_exotic", "Extract previews, metadata and archive inventories"),
    "auto-convert": ("auto_convert", "Experimentally convert SVG and DWG"),
}


def invoke(command, arguments):
    module_name, _ = COMMANDS[command]
    module = import_module(f".{module_name}", package=__package__)
    return module.main([str(argument) for argument in arguments])


def run(argv):
    from .ocr import add_arguments, validate_arguments

    parser = argparse.ArgumentParser(
        prog="silver-transfer run",
        description="Fill, optionally recover and index, then audit and export.",
    )
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--recover", action="store_true", help="Classify and inspect unsupported formats")
    parser.add_argument("--auto-convert", action="store_true", help="Run experimental SVG/DWG adapters")
    parser.add_argument("--oda-path", type=Path)
    parser.add_argument("--archive-temp-dir", type=Path)
    parser.add_argument("--index", action="store_true", help="Build a keyword index")
    parser.add_argument("--defer-handoff", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--proofread-text", action="store_true",
                        help="Rà soát đoạn PDF/CAD/OCR nghi lỗi bằng Ollama cục bộ")
    parser.add_argument("--proofread-model", default="qwen3.5:4b")
    parser.add_argument("--proofread-limit", type=int, default=30,
                        help="Số đoạn tối đa gửi Ollama; 0 là không giới hạn")
    parser.add_argument("--pause-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--reuse-base", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--pdf-semantic", action="store_true",
                        help="Đọc trang scan của PDF bằng pipeline VLM semantic "
                             "(thay cho OCR legacy trên các trang đó)")
    parser.add_argument("--pdf-semantic-mode", default="BALANCED",
                        choices=("FAST", "BALANCED", "HIGH_ACCURACY"))
    parser.add_argument("--pdf-semantic-model", default="qwen3.5:4b")
    parser.add_argument("--pdf-verifier-model", default="qwen3.5:9b")
    parser.add_argument("--pdf-no-verify", action="store_true",
                        help="Không kiểm chứng trường critical bằng model thứ hai")
    parser.add_argument("--pdf-adaptive", action="store_true",
                        help="Trích xuất PDF thích ứng nhẹ (offline, không VLM) "
                             "thay cho pipeline VLM semantic")
    parser.add_argument("--word-adaptive", action="store_true",
                        help="Trích xuất Word (.docx/.docm/.doc) thích ứng nhẹ "
                             "(offline, deterministic) theo cấu trúc tài liệu")
    parser.add_argument("--ppt-adaptive", action="store_true",
                        help="Trích xuất PowerPoint (.pptx/.pptm/.ppsx/.ppt) thích ứng nhẹ "
                             "(offline, deterministic) theo cấu trúc slide")
    parser.add_argument("--text-adaptive", action="store_true",
                        help="Trích xuất Text/Diagnostic (.txt .log .slog .tlog .err .wrn .lst) "
                             "thích ứng nhẹ (offline, deterministic): FULL/PROFILE extraction")
    parser.add_argument("--structured-adaptive", action="store_true",
                        help="Trích xuất Structured/Code/Markup/Config (.json .xml .yaml .sql .html .css "
                             ".py .js .sh .ini .toml ...) thích ứng nhẹ (offline, deterministic): "
                             "FULL/PROFILE/SEMANTIC extraction, che giá trị nhạy cảm")
    add_arguments(parser)
    args = parser.parse_args(argv)
    validate_arguments(parser, args)

    raw = args.raw_root.resolve()
    template = args.template.resolve()
    out = args.out.resolve()
    if not raw.is_dir() or not template.is_file():
        parser.error("--raw-root must be a directory and --template must be a file")
    if out.is_relative_to(raw):
        parser.error("--out must be outside --raw-root")
    if out.exists():
        parser.error("--out already exists. Choose a new directory.")
    out.mkdir(parents=True)

    silver = out / "silver_filled.jsonl"
    base = out / "silver_base.jsonl" if args.recover or args.auto_convert else silver
    raw_args = ["--raw-root", raw]
    silver_args = ["--silver", silver, *raw_args]
    ocr_args = [
        "--ocr", args.ocr, "--ocr-device", args.ocr_device,
        "--ocr-min-confidence", args.ocr_min_confidence,
    ] if args.ocr else []
    if args.tesseract_path:
        ocr_args.extend(["--tesseract-path", args.tesseract_path, "--tesseract-languages", args.tesseract_languages])
    oda_args = ["--oda-path", args.oda_path] if args.oda_path else []
    pause_args = ["--pause-file", args.pause_file] if args.pause_file else []
    reuse_args = ["--reuse-base", args.reuse_base] if args.reuse_base else []
    archive_args = ["--archive-temp-dir", args.archive_temp_dir] if args.archive_temp_dir else []
    pdf_args = []
    if args.pdf_semantic:
        pdf_args = ["--pdf-semantic", "--pdf-semantic-mode", args.pdf_semantic_mode,
                    "--pdf-semantic-model", args.pdf_semantic_model,
                    "--pdf-verifier-model", args.pdf_verifier_model]
        if args.pdf_no_verify:
            pdf_args.append("--pdf-no-verify")
    if args.pdf_adaptive:
        pdf_args.append("--pdf-adaptive")
    if args.word_adaptive:
        pdf_args.append("--word-adaptive")
    if args.ppt_adaptive:
        pdf_args.append("--ppt-adaptive")
    if args.text_adaptive:
        pdf_args.append("--text-adaptive")
    if args.structured_adaptive:
        pdf_args.append("--structured-adaptive")
    invoke("fill", ["--template", template, "--output", base, *raw_args, *ocr_args, *oda_args,
                    *archive_args, *pause_args, *reuse_args, *pdf_args])
    if os.environ.get("SILVER_PROGRESS") == "1":
        print("SILVER_PROGRESS " + json.dumps({"event": "finalize_batch", "path": str(silver)}), flush=True)

    if args.recover or args.auto_convert:
        classified = out / "unsupported"
        invoke("recover", ["--silver", base, *raw_args, "--out", classified])
        sources = []
        enrichment_args = [
            "--enrichment", classified / "unsupported_enrichment.jsonl", *raw_args,
        ]
        if args.recover:
            invoke("recover-exotic", [*enrichment_args, "--out", out / "exotic"])
            sources.append(("recover-exotic", out / "exotic", "recovery_v2.jsonl"))
        if args.auto_convert:
            converter_args = [*enrichment_args, "--out", out / "converted"]
            if args.oda_path:
                converter_args.extend(["--oda-path", args.oda_path])
            invoke("auto-convert", converter_args)
            sources.append(("auto-convert", out / "converted", "results.jsonl"))
        from .merge_extraction import merge
        merge(base, silver, sources)

    if os.environ.get("SILVER_AERO_ENABLED") == "1":
        from core.processing.ocr_review import filter_aero_filled, export_aero_search
        if base == silver:
            from shutil import copyfile
            copyfile(silver, out / "silver_base.jsonl")
        if not args.defer_handoff and (args.index or args.ocr):
            export_aero_search(out / "silver_base.jsonl")
        filter_aero_filled(silver)

    from core.processing.text_correction import clean_silver
    correction_stats = clean_silver(
        silver,
        model=args.proofread_model if args.proofread_text else None,
        max_calls=args.proofread_limit,
    )
    (out / "text_correction_usage.json").write_text(
        json.dumps(correction_stats, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    if not args.defer_handoff:
        from core.processing.ocr_review import separate_image_ocr_details

        separate_image_ocr_details(silver)
    if (args.index or args.ocr) and not args.defer_handoff:
        # V4: nếu có aero_search.jsonl (AERO export verified+searchable) thì
        # nạp thêm vào keyword index với state riêng để xếp hạng.
        aero_args = (["--aero-search", str(out / "aero_search.jsonl")]
                     if (out / "aero_search.jsonl").is_file() else [])
        invoke("index", ["build", *silver_args, *aero_args,
                         "--out", out / "search"])
    if not args.defer_handoff:
        invoke("finalize", [*silver_args, "--out", out / "handoff"])
    print(f"Silver Transfer output: {out}")


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="silver-transfer",
        description="Convert Bronze project files into Silver artifacts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Commands:\n  run             Run several conversion stages together\n" + "\n".join(
            f"  {command:16} {description}" for command, (_, description) in COMMANDS.items()
        ),
    )
    parser.add_argument("command", choices=("run", *COMMANDS), metavar="COMMAND")
    if not arguments:
        parser.print_help()
        return
    command = parser.parse_args(arguments[:1]).command
    if command == "run":
        run(arguments[1:])
    else:
        code = invoke(command, arguments[1:])
        if code:
            raise SystemExit(code)
