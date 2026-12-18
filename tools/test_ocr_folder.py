"""Chạy pipeline OCR (regions + ensemble) trên toàn bộ ảnh trong một thư mục.

Ví dụ:
    .venv-gpu\\Scripts\\python.exe tools\\test_ocr_folder.py "C:\\...\\server test" --device gpu
    ... --limit 10              # smoke test 10 ảnh đầu
    ... --no-regions            # so sánh với đường tile cũ
    ... --no-ensemble           # chỉ đọc lần một, không hợp nhất 3 engine

Kết quả ghi vào data/output/ocr-folder-<thời điểm>/:
    rows.jsonl       - từng dòng OCR kèm trường "file" nguồn
    per-image.jsonl  - thống kê từng ảnh (số dòng, sửa, cờ, lỗi, thời gian)
    summary.json     - tổng kết cả đợt

Chạy lại sẽ tự bỏ qua những ảnh đã có kết quả trong per-image.jsonl (resume).
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".emf"}


def main():
    ap = argparse.ArgumentParser(description="Test OCR toàn bộ ảnh trong một thư mục.")
    ap.add_argument("folder", nargs="?",
                    default=r"C:\Users\thinh.nq\OneDrive - ACONS\Documents\silverextractor\server test")
    ap.add_argument("--out", type=Path, default=None, help="Thư mục kết quả (mặc định data/output/ocr-folder-<ts>)")
    ap.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N ảnh đầu tiên (0 = tất cả)")
    ap.add_argument("--min-confidence", type=float, default=0.85)
    ap.add_argument("--regions", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ensemble", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--no-marks", action="store_true",
                    help="thêm content_no_marks sau OCR, giữ chữ gốc và các lượt đọc bổ sung")
    ap.add_argument("--llm-diacritic", action="store_true",
                    help="pass LLM gán dấu + tìm khuyết qua Ollama (cần Ollama local chạy)")
    ap.add_argument("--llm-model", default="qwen3.5:4b")
    ap.add_argument("--llm-limit", type=int, default=0,
                    help="hạn mức số lượt gọi Ollama (0 = không giới hạn)")
    ap.add_argument("--tesseract", default=r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    args = ap.parse_args()

    root = Path(args.folder)
    if not root.is_dir():
        raise SystemExit(f"Không thấy thư mục: {root}")
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if args.limit:
        files = files[: args.limit]

    out_dir = args.out or Path("data/output") / f"ocr-folder-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = out_dir / "per-image.jsonl"
    rows_path = out_dir / "rows.jsonl"

    done = set()
    if per_image_path.exists():
        with per_image_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["file"])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = [p for p in files if str(p.relative_to(root)) not in done]
    print(f"{len(files)} ảnh | bỏ qua {len(files) - len(todo)} đã chạy | còn {len(todo)}", flush=True)
    if not todo:
        return

    tesseract = args.tesseract if Path(args.tesseract).exists() else None
    from core.ocr.ocr_router import open_ocr

    if args.no_marks:
        print(f"Khởi tạo OCR: device={args.device} NO-MARKS (xuất thêm chữ không dấu) "
              f"regions={args.regions}", flush=True)
        ocr = open_ocr("paddle", args.min_confidence, args.device, no_marks=True,
                       regions=args.regions, ensemble=args.ensemble, tesseract_path=tesseract)
    else:
        print(f"Khởi tạo OCR: device={args.device} regions={args.regions} "
              f"ensemble={args.ensemble} tesseract={tesseract or '(tự dò)'}", flush=True)
        ocr = open_ocr("paddle", args.min_confidence, args.device, tesseract_path=tesseract,
                       ensemble=args.ensemble, regions=args.regions)

    totals = {"images": 0, "rows": 0, "sua": 0, "co": 0, "giu": 0, "errors": 0, "seconds": 0.0,
              "llm_dau": 0, "llm_khuyet": 0}
    fixer = None
    if args.llm_diacritic:
        from core.ai.ocr_diacritic import DiacriticFixer

        fixer = DiacriticFixer(args.llm_model, audit_path=out_dir / "llm_audit.jsonl",
                               limit=args.llm_limit)
        print(f"LLM gán dấu: model={args.llm_model} hạn mức={args.llm_limit or 'không'}", flush=True)
    with per_image_path.open("a", encoding="utf-8") as stats_f, \
            rows_path.open("a", encoding="utf-8") as rows_f:
        for index, path in enumerate(todo, 1):
            relative = str(path.relative_to(root))
            started = time.time()
            record = {"file": relative}
            rows, sua, co = [], 0, 0
            try:
                rows = ocr.image(path)
                if fixer:
                    from core.ai.ocr_diacritic import fix_image
                    rows, llm_stats = fix_image(fixer, path, rows)
                    totals["llm_dau"] += llm_stats.get("dau", 0)
                    totals["llm_khuyet"] += llm_stats.get("khuyet", 0)
                    if llm_stats:
                        record["llm"] = llm_stats
                for row in rows:
                    meta = row.get("provenance") or {}
                    if "ensemble_before" in meta:
                        sua += 1
                    elif meta.get("ensemble_flag"):
                        co += 1
                    rows_f.write(json.dumps({**row, "file": relative}, ensure_ascii=False) + "\n")
                record.update(rows=len(rows), sua=sua, co=co, giu=len(rows) - sua - co)
                status = "ok"
            except Exception as error:
                # Một ảnh hỏng không được chặn cả đợt chạy.
                record.update(rows=0, sua=0, co=0, giu=0,
                              error=f"{type(error).__name__}: {error}",
                              traceback=traceback.format_exc(limit=3))
                status = "error"
                totals["errors"] += 1
            seconds = round(time.time() - started, 1)
            record["seconds"] = seconds
            stats_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats_f.flush()
            rows_f.flush()
            totals.update(images=totals["images"] + 1, rows=totals["rows"] + len(rows),
                          sua=totals["sua"] + sua, co=totals["co"] + co,
                          giu=totals["giu"] + (len(rows) - sua - co),
                          seconds=round(totals["seconds"] + seconds, 1))
            print(f"[{index}/{len(todo)}] {status} | {relative} | {len(rows)} dòng | "
                  f"{sua} sửa | {co} cờ | {seconds}s", flush=True)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump({**totals, "device": args.device, "regions": args.regions,
                       "ensemble": args.ensemble,
                       "no_marks": args.no_marks,
                       "llm_model": args.llm_model if args.llm_diacritic else None,
                       "folder": str(root), "out": str(out_dir)},
                  f, ensure_ascii=False, indent=2)
    print(f"\nXong: {totals['images']} ảnh | {totals['rows']} dòng | {totals['sua']} sửa | "
          f"{totals['co']} cờ | {totals['errors']} lỗi | {totals['seconds']}s")
    print(f"Kết quả: {(out_dir).resolve()}")


if __name__ == "__main__":
    main()
