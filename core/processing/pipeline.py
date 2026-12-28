"""Điều phối quy trình Silver từ template hoặc manifest đến upload_ready."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from core.source.manifest import read_jobs
from core.source.folder_scanner import scan_folder
from core.source.local_client import file_index, resolve_file
from core.source.exclusions import excluded_record
from core.source.smb_client import resolve_share
from core.processing.job_state import (
    DEFAULT_JOB_TEMP_DIR, job_environment, log_event, output_folder_name, retain_partial, run_command,
    save_batch_errors, save_json, summarize, summarize_errors,
)
from core.ai.ai_client import DEFAULT_MODEL, OllamaClient
from contextlib import ExitStack
from core.ai.llm_policy import apply_batch_policy, llm_enabled
from core.ai.agents import ROLES, run_agents
from core.processing.pause import FILE_PAUSE_REQUEST, PAUSE_REQUEST, PAUSED_EXIT_CODE
from core.processing.job_history import checkpoint_path, job_identity, lock_job
from core.processing.cost_preflight import PRIORITY_RANK, PreflightConfig, estimate_path
from core.processing.job_queue import JobQueue, job_id_for, plan_order
from core.processing.record_progress import emit_record
from core.processing.source_protection import guard_destination, verify_source
from core.processing.proposed_labels import label_batch, write_report
from core.processing.image_outputs import MARKER, batch_folders
from core.ocr.tesseract_engine import TesseractReader, find_tesseract


ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "pipeline"
DATA = ROOT / "data"
OCR_GROUPS = {"pdf", "xps", "archive"}
WORD_GROUPS = {"word-docx", "word-doc-chuyen-doi"}
PPT_GROUPS = {"slide-pptx", "slide-ppt-chuyen-doi"}
TEXT_GROUPS = {"van-ban", "nhat-ky-ky-thuat"}
# Structured/Code/Markup/Config cùng nhóm thư mục với Text (mapping nhóm nằm
# ngoài repo); fill_silver phân lưu theo đuôi tệp nên hai cờ có thể bật cùng lúc.
STRUCTURED_GROUPS = {"van-ban", "nhat-ky-ky-thuat"}


def progress(event, **fields):
    if os.environ.get("SILVER_PROGRESS") == "1":
        print("SILVER_PROGRESS " + json.dumps({"event": event, **fields}), flush=True)


def run(options):
    if options.no_content:
        for flag in ("vlm", "llm_diacritic", "pdf_semantic", "pdf_adaptive", "word_adaptive",
                     "ppt_adaptive", "text_adaptive", "structured_adaptive",
                     "aero", "font_agents", "file_describe", "semantic_review"):
            setattr(options, flag, False)
        options.agents = None
        options.oda_path = options.tesseract_path = options.archive_temp_dir = None
    if getattr(options, "pdf_semantic", False) and getattr(options, "pdf_adaptive", False):
        raise ValueError("Chọn một trong hai: PDF Semantic (VLM) hoặc PDF Adaptive (offline, không VLM).")
    apply_batch_policy(options)
    started = datetime.now(timezone.utc)
    output = (options.output or DATA / "output" / output_folder_name(started)).resolve()
    raw = resolve_share(options.raw_root) if str(options.raw_root).startswith("\\\\") else options.raw_root.resolve(strict=True)
    guard_destination(output, raw, inspect_existing=True)
    if not raw.is_dir():
        raise ValueError(f"Nguồn phải là thư mục: {raw}")
    if output.is_relative_to(raw) or DATA.is_relative_to(raw):
        raise ValueError("Thư mục đầu ra phải nằm ngoài thư mục nguồn.")
    source_arg = options.template or options.manifest
    source = source_arg.resolve(strict=not options.resume) if source_arg else None
    if source and not options.resume and not source.is_file():
        raise ValueError(f"Đầu vào phải là tệp: {source}")
    oda = options.oda_path.resolve(strict=True) if options.oda_path else None
    if oda and not oda.is_file():
        raise ValueError(f"Đường dẫn ODA phải trỏ đến tệp thực thi: {oda}")
    tesseract = options.tesseract_path.resolve(strict=True) if options.tesseract_path else None
    if tesseract and not tesseract.is_file():
        raise ValueError(f"Đường dẫn Tesseract phải trỏ đến tệp thực thi: {tesseract}")
    archive_temp_dir = getattr(options, "archive_temp_dir", None)
    if archive_temp_dir:
        options.archive_temp_dir = archive_temp_dir.resolve()
        guard_destination(options.archive_temp_dir, raw)
        try:
            with TemporaryDirectory(prefix="silver_archive_", dir=options.archive_temp_dir):
                pass
        except OSError as error:
            raise ValueError(f"Không dùng được thư mục giải nén tạm {options.archive_temp_dir}: {error}") from error
    if options.agents:
        OllamaClient(options.agents["model"]).check(vision=False)
    if options.vlm:
        try:
            OllamaClient(options.vlm_model).check()
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(
                f"AI đã bật nhưng Ollama hoặc model {options.vlm_model} chưa sẵn sàng. "
                f"Mở Ollama và kiểm tra model trước khi chạy. Chi tiết: {error}"
            ) from error
    if options.llm_diacritic:
        from core.ai.ocr_diacritic import DiacriticFixer
        try:
            DiacriticFixer(options.llm_model)
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(
                f"LLM gán dấu đã bật nhưng Ollama hoặc model {options.llm_model} chưa sẵn sàng. "
                f"Mở Ollama và kiểm tra model trước khi chạy. Chi tiết: {error}"
            ) from error
    job_id = job_identity(output)
    images_root = getattr(options, "cad_images_dir", None)
    if images_root:
        images_root = options.cad_images_dir = images_root.resolve(strict=True)
        if not images_root.is_dir() or images_root.is_relative_to(raw):
            raise ValueError("Thư mục ảnh CAD phải tồn tại và nằm ngoài nguồn.")
    cad_images = images_root / job_id if images_root else None
    for destination in (DATA / "jobs" / job_id, DATA / "logs" / f"{job_id}.log",
                        DEFAULT_JOB_TEMP_DIR, DATA / "cache", cad_images):
        if destination is not None:
            guard_destination(destination, raw, inspect_existing=True)
    ifc_elements = output / "ifc_elements" if options.export_ifc_elements else None
    cad_unicode_debug = output / "cad_unicode_debug" if getattr(options, "cad_unicode_debug", False) else None
    if not options.resume:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise ValueError(f"Thư mục kết quả đã tồn tại. Chọn thư mục khác hoặc chạy lại: {output}") from error
    if cad_images:
        cad_images.mkdir(parents=True, exist_ok=True)
        save_json(output / "cad_images_location.json", {
            "path": str(cad_images),
            "job_id": job_id,
            "note": "Contains full CAD previews and proxy-only previews when cached proxy graphics exist.",
        })
    job = DATA / "jobs" / job_id
    checkpoint = job / "checkpoint.json"
    if options.resume and not checkpoint.is_file():
        job = output
        checkpoint = job / "checkpoint.json"
    if options.resume and not checkpoint.is_file():
        raise ValueError(f"Không tìm thấy checkpoint cho {output}")
    log_path = DATA / "logs" / f"{job_id}.log"
    for directory in (job, log_path.parent, DEFAULT_JOB_TEMP_DIR, DATA / "cache"):
        directory.mkdir(parents=True, exist_ok=True)
    with lock_job(output), TemporaryDirectory(prefix="silver-", dir=DEFAULT_JOB_TEMP_DIR) as scratch:
        if job != output:
            save_json(output / "job_location.json", {"job_directory": str(job), "log_file": str(log_path)})
        with job_environment(scratch, DATA / "cache", cad_images=cad_images, raw_root=raw,
                             ifc_elements=ifc_elements, cad_unicode_debug=cad_unicode_debug), \
                log_path.open("a", encoding="utf-8") as log:
            try:
                if cad_images:
                    log_event(log, f"Thư mục ảnh CAD: {cad_images}")
                with verify_source(raw, output / "source_integrity.json", options.verify_source):
                    return process_job(options, output, raw, source, oda, tesseract, started, checkpoint, log)
            except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
                log_event(log, f"Job dừng: {error}")
                raise


def process_job(options, output, raw, source, oda, tesseract, started, checkpoint, log):
    options.no_content = getattr(options, "no_content", False)
    with ExitStack() as resources:
        return _process_job(options, output, raw, source, oda, tesseract, started, checkpoint, log, resources)


def _process_job(options, output, raw, source, oda, tesseract, started, checkpoint, log, resources):
    job = checkpoint.parent
    if options.resume:
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        saved = state["settings"].get("tesseract")
        if not tesseract and saved:
            tesseract = Path(saved).resolve(strict=True)
    settings = {
        "raw_root": str(raw), "source": str(source) if source else None,
        "source_mode": "template" if options.template else "manifest" if options.manifest else "scan",
        "project": options.project, "oda": str(oda) if oda else None,
        "tesseract": str(tesseract) if tesseract else None, "languages": options.tesseract_languages,
        "ocr_device": options.ocr_device, "processing_group": options.processing_group,
        "batch_size": options.batch_size, "server_uploaded_at": options.server_uploaded_at,
    }
    if options.no_content:
        settings["no_content"] = True
    if not llm_enabled() and not options.no_content:
        settings["llm_enabled"] = False
    if options.resume and not options.no_content and state["settings"].get("llm_enabled", True) != llm_enabled():
        raise ValueError("Để tiếp tục, đặt công tắc LLM/VLM giống lúc bắt đầu job.")
    if options.vlm:
        settings.update(vlm_model=options.vlm_model, vlm_limit=options.vlm_limit)
    if options.llm_diacritic:
        settings.update(llm_model=options.llm_model, llm_limit=options.llm_limit)
    if options.aero:
        settings.update(aero=True)
    if getattr(options, "pdf_semantic", False):
        settings.update(pdf_semantic=True,
                        pdf_semantic_mode=getattr(options, "pdf_semantic_mode", "BALANCED"),
                        pdf_semantic_model=getattr(options, "pdf_semantic_model",
                                                   "qwen3.5:4b"),
                        pdf_verifier_model=getattr(options, "pdf_verifier_model",
                                                   "qwen3.5:9b"),
                        pdf_no_verify=getattr(options, "pdf_no_verify", False),
                        pdf_retry_failed=getattr(options, "pdf_retry_failed", False))
    if getattr(options, "pdf_adaptive", False):
        settings.update(pdf_adaptive=True)
    if getattr(options, "word_adaptive", False):
        settings.update(word_adaptive=True)
    if getattr(options, "ppt_adaptive", False):
        settings.update(ppt_adaptive=True)
    if getattr(options, "text_adaptive", False):
        settings.update(text_adaptive=True)
    if getattr(options, "structured_adaptive", False):
        settings.update(structured_adaptive=True)
    if options.font_agents:
        settings.update(font_agents=True, font_model=options.font_model)
    if options.file_describe:
        settings.update(file_describe=True, describe_model=options.describe_model)
    if options.semantic_review:
        settings.update(semantic_review=True, semantic_model=options.semantic_model)
    if options.similar_files:
        settings["similar_files"] = True
    if options.verify_source:
        settings["verify_source"] = True
    elif options.resume and "verify_source" in state["settings"]:
        settings["verify_source"] = False
    if options.agents:
        settings["agents"] = options.agents
    if options.proposed_labels:
        settings["proposed_labels"] = True
    if options.test_limit is not None:
        settings["test_limit"] = options.test_limit
    if getattr(options, "archive_temp_dir", None):
        settings["archive_temp_dir"] = str(options.archive_temp_dir)
    if getattr(options, "cad_images_dir", None):
        settings["cad_images_dir"] = str(options.cad_images_dir)
    if options.export_ifc_elements:
        settings["export_ifc_elements"] = True
    if getattr(options, "cad_unicode_debug", False):
        settings["cad_unicode_debug"] = True
    # Smart Priority Queue — chỉ ghi setting KHÁC mặc định để kiểm tra resume
    # không phá checkpoint của job cũ tạo trước khi có tính năng này.
    if getattr(options, "no_priority_queue", False):
        settings["no_priority_queue"] = True
    if getattr(options, "defer_after_priority", "P3") != "P3":
        settings["defer_after_priority"] = options.defer_after_priority
    if getattr(options, "max_batch_retries", 2) != 2:
        settings["max_batch_retries"] = options.max_batch_retries
    if tuple(getattr(options, "preflight_brackets", (10, 50, 100))) != (10, 50, 100):
        settings["preflight_brackets"] = list(options.preflight_brackets)
    if getattr(options, "preflight_p5_pages", 400) != 400:
        settings["preflight_p5_pages"] = options.preflight_p5_pages
    if options.resume:
        if state["settings"] != settings:
            raise ValueError("Cấu hình phải giống lần chạy đầu để tiếp tục.")
        manifest = Path(state["manifest"])
    else:
        manifest = source
        log_event(log, f"Bắt đầu: {output}")
        if not options.manifest:
            inventory = job / "input.jsonl"
            if options.template and options.no_content:
                from core.source.pending_export import filter_pending_template
                log_event(log, filter_pending_template(source, raw, inventory))
            elif options.template:
                with source.open(encoding="utf-8-sig") as incoming, inventory.open("w", encoding="utf-8") as dest:
                    for line in incoming:
                        if line.strip():
                            try:
                                record = json.loads(line)
                            except ValueError:
                                record = None
                            if not isinstance(record, dict) or not excluded_record(record):
                                dest.write(line)
            else:
                scan_folder(raw, options.project, inventory, limit=options.test_limit or None)
            manifest = split_template(options, output, inventory, raw, started, log)
        else:
            _, inventory_jobs = read_jobs(manifest, output, options.processing_group)
            with (job / "input.jsonl").open("wb") as inventory:
                for _, template, _ in inventory_jobs:
                    with template.open(encoding="utf-8-sig") as stream:
                        for line in stream:
                            if line.strip():
                                inventory.write((line.rstrip("\r\n") + "\n").encode("utf-8"))
        state = {
            "settings": settings, "manifest": str(manifest), "output": str(output),
            "python": sys.executable, "completed_batches": [], "status": "running",
        }
        save_json(checkpoint, state)

    layout, jobs = read_jobs(manifest, output, options.processing_group)
    ocr_batch_groups = OCR_GROUPS
    if getattr(options, "word_adaptive", False):
        ocr_batch_groups = OCR_GROUPS | WORD_GROUPS
    if getattr(options, "ppt_adaptive", False):
        ocr_batch_groups = ocr_batch_groups | PPT_GROUPS
    if not options.no_content and not tesseract and any(batch["processing_group"] in ocr_batch_groups for batch, _, _ in jobs):
        detected = find_tesseract()
        if detected:
            try:
                TesseractReader(detected, options.tesseract_languages)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                log_event(log, f"Tesseract tự dò chưa dùng được, tiếp tục với cấu hình tài liệu: {error}")
            else:
                tesseract = detected
                log_event(log, f"Tesseract tự dò: {tesseract}")
    completed = set(state["completed_batches"])
    uploader = None
    if layout and options.test_limit is None:
        from core.export.folder_exporter import IncrementalExport, identity
        limit = json.loads(manifest.read_text(encoding="utf-8-sig"))["batch_size_limit"]
        uploader = IncrementalExport(output, limit)
    if options.resume and state["status"] == "paused":
        (output / PAUSE_REQUEST).unlink(missing_ok=True)
        (output / FILE_PAUSE_REQUEST).unlink(missing_ok=True)
    project_totals = Counter(batch["project"] for batch, _, _ in jobs) if layout else Counter()
    project_files = Counter()
    project_files_saved = Counter()
    by_name, by_relative = ({}, {}) if options.no_content else file_index(raw)
    match_counts = {}
    partial_matches = {}
    pending_records = {}
    for batch, template, _ in jobs:
        matched = 0
        matched_ids = set()
        batch_id = batch["batch_id"]
        keep = batch_id not in completed and not options.no_priority_queue
        records = []
        with template.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if options.no_content:
                    matched += 1
                    if keep:
                        records.append((record, None))
                    continue
                path, _ = resolve_file(record, raw, by_name, by_relative)
                if path is not None:
                    matched += 1
                    if uploader:
                        matched_ids.add(identity(record))
                    if keep:
                        records.append((record, path))
        if uploader and 0 < matched < batch["record_count"]:
            partial_matches[batch_id] = matched_ids
        match_counts[batch_id] = matched
        if keep:
            pending_records[batch_id] = records
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "skipped_batches.json", {
        "batch_ids": [batch["batch_id"] for batch, _, _ in jobs
                      if not match_counts.get(batch["batch_id"], batch["record_count"])],
    })
    if layout:
        for batch, _, _ in jobs:
            matched = match_counts.get(batch["batch_id"], batch["record_count"])
            project_files[batch["project"]] += matched
            if batch["batch_id"] in completed:
                project_files_saved[batch["project"]] += matched
    project_done = Counter(
        batch["project"] for batch, _, _ in jobs if layout and batch["batch_id"] in completed
    )
    project_positions = {project: index for index, project in enumerate(project_totals, 1)}
    remaining = options.vlm_limit
    if options.vlm and remaining:
        for batch, _, directory in jobs:
            if batch["batch_id"] in completed:
                for report_name in ("vlm_usage.json", "text_correction_usage.json"):
                    report = directory / report_name
                    if report.is_file():
                        remaining -= json.loads(report.read_text(encoding="utf-8")).get("calls", 0)
    progress(
        "job", total=sum(match_counts.get(batch["batch_id"], batch["record_count"]) for batch, _, _ in jobs),
        done=sum(match_counts.get(batch["batch_id"], batch["record_count"])
                 for batch, _, _ in jobs if batch["batch_id"] in completed),
    )
    # --- Smart Priority Queue: preflight → SQLite queue → kế hoạch P0–P3 / defer ---
    queue = None
    plan = None
    if not options.no_priority_queue:
        try:
            queue = JobQueue(job / "queue.sqlite")
            resources.callback(queue.close)
            recovered = queue.recover_processing()
            if recovered:
                log_event(log, f"Queue: khôi phục {recovered} job PROCESSING về PENDING "
                               "(worker cũ đã chết — lock_job đã được process mới nắm).")
            preflight = PreflightConfig(
                scan_brackets=tuple(getattr(options, "preflight_brackets", (10, 50, 100))),
                p5_ocr_pages=getattr(options, "preflight_p5_pages", 400),
            )
            tasks = []
            for batch_id, records in pending_records.items():
                for record, path in records:
                    if path is None:
                        continue
                    try:
                        tasks.append((batch_id, job_id_for(record), path))
                    except ValueError:
                        continue
            estimates = {}
            if tasks:
                from concurrent.futures import ThreadPoolExecutor, as_completed
                with ThreadPoolExecutor(max_workers=8) as pool:
                    futures = {pool.submit(estimate_path, path, preflight): (batch_id, jid)
                               for batch_id, jid, path in tasks}
                    for future in as_completed(futures):
                        batch_id, jid = futures[future]
                        try:
                            estimates.setdefault(batch_id, {})[jid] = future.result()
                        except Exception as exc:  # estimate_path không raise; phòng hờ
                            log_event(log, f"Preflight bỏ qua một tệp: {type(exc).__name__}: {exc}")
                log_event(log, f"Preflight: ước lượng chi phí {len(tasks)} tệp "
                               "(metadata + sample ≤5 trang, không OCR/render).")
            for batch_id, records in pending_records.items():
                queue.sync_batch(batch_id, [record for record, _ in records],
                                 estimates.get(batch_id))
            queue.mark_batches_completed(completed)
            aggregates = queue.batch_aggregates(pending_records)
            plan = plan_order(jobs, aggregates, completed,
                              getattr(options, "defer_after_priority", "P3"))
            deferred_count = 0
            for batch, _, _, meta in plan:
                if meta["phase"] == 1:
                    deferred_count += 1
                    log_event(log, queue.deferred_reason(batch["batch_id"])
                              or f"[DEFERRED] {batch['batch_id']} · Priority: {meta['priority']}")
                    queue.set_batch_status(batch["batch_id"], "DEFERRED")
            progress("queue", total_files=sum(len(r) for r in pending_records.values()),
                     **queue.stats())
            log_event(log, f"Xếp hàng ưu tiên: {len(plan)} lô chờ xử lý "
                           f"({deferred_count} lô defer sang pha sau).")
        except Exception as exc:  # safety valve: hàng đợi lỗi ⇒ chạy theo thứ tự manifest
            log_event(log, f"Không dựng được hàng đợi ưu tiên, chạy theo thứ tự manifest: "
                           f"{type(exc).__name__}: {exc}")
            queue = None
            plan = None
    if plan is None:
        plan = [(batch, template, directory,
                 {"priority": "", "estimated_cost": 0.0, "phase": 0, "manifest_index": index})
                for index, (batch, template, directory) in enumerate(jobs)
                if batch["batch_id"] not in completed]
    if options.resume:
        log_event(log, f"Tiếp tục job. Đã hoàn tất {len(completed)}/{len(jobs)} lô.")
        for batch, _, directory in jobs:
            if batch["batch_id"] in completed:
                for folder in batch_folders(directory):
                    if not (folder / "errors.jsonl").is_file():
                        save_batch_errors(folder)
        summarize_errors(job, jobs, completed, stopped_batches=state.get("failed_details", ()))
    publish_order = list(state.get("publish_order") or [])
    published_ids = set(publish_order)

    def publish_batch(batch):
        if not uploader:
            return
        selected = partial_matches.get(batch["batch_id"])
        if selected is not None:
            batch = dict(batch, records=[r for r in batch["records"] if identity(r) in selected],
                         record_count=match_counts[batch["batch_id"]])
        count = uploader.publish(batch)
        if batch["batch_id"] not in published_ids:
            published_ids.add(batch["batch_id"])
            publish_order.append(batch["batch_id"])
            state["publish_order"] = publish_order
            save_json(checkpoint, state)
        log_event(log, f"Upload ready: {batch['batch_id']} · {count} JSONL")
        progress("batch_exported", path=str(output / "upload_ready"), files=count)

    if uploader:
        # Validate + replay publish order: số chunk trong upload_ready nhất quán
        # với lần chạy gốc dù thứ tự xử lý lô thay đổi (spec §7).
        for batch, _, directory in jobs:
            if batch["batch_id"] in completed and not all(
                    (folder / "silver_filled.jsonl").is_file() for folder in batch_folders(directory)):
                raise ValueError(f"Thiếu kết quả của lô đã đánh dấu hoàn tất: {batch['batch_id']}")
        by_id = {batch["batch_id"]: batch for batch, _, _ in jobs}
        if publish_order:
            for batch_id in publish_order:
                if batch_id in by_id:
                    publish_batch(by_id[batch_id])
                    # The previous run may have stopped between publish and
                    # completion checkpoints. Replay already validated its files.
                    if batch_id not in completed:
                        completed.add(batch_id)
                        state["completed_batches"].append(batch_id)
                        if state.get("paused_batch") == batch_id:
                            state.pop("paused_batch")
                        if state.get("label_batch") == batch_id:
                            state.pop("label_batch")
                            state.pop("label_batch_calls", None)
                        if queue:
                            queue.set_batch_status(batch_id, "COMPLETED", completed=True)
                        save_json(checkpoint, state)
                        log_event(log, f"Đã khôi phục lô đã xuất: {batch_id}")
        else:
            for batch, _, _ in jobs:
                if batch["batch_id"] in completed:
                    publish_batch(batch)

    queue_list = [item for item in plan if item[0]["batch_id"] not in completed]
    cursor = 0
    failed_ids = []
    while cursor < len(queue_list):
        batch, template, directory, meta = queue_list[cursor]
        cursor += 1
        batch_id = batch["batch_id"]
        number = cursor
        matched = match_counts.get(batch_id, batch["record_count"])
        if not matched:
            log_event(log, f"Bỏ qua lô {number}/{len(queue_list)}: {batch['record_count']} tệp không đối chiếu được trong thư mục nguồn.")
            progress("batch", number=number, total=len(queue_list), group=batch["processing_group"],
                     project=batch.get("project"), files=0)
            continue
        if (output / PAUSE_REQUEST).is_file() or (output / FILE_PAUSE_REQUEST).is_file():
            return pause_job(output, job, jobs, completed, checkpoint, state, log)
        if queue:
            queue.set_batch_status(batch_id, "PROCESSING", started=True)
            progress("batch_processing", batch=batch_id, priority=meta["priority"],
                     estimated_cost=round(meta["estimated_cost"], 1),
                     phase="defer" if meta["phase"] else "main")
        labeling = state.get("label_batch") == batch["batch_id"]
        if directory.exists() and not labeling:
            for folder in list(batch_folders(directory)):
                if folder.exists():
                    retain_partial(output, folder)
        project = batch["project"] if layout else None
        if project:
            progress("project", name=project, number=project_positions[project],
                     total=len(project_totals), done=project_done[project], batches=project_totals[project],
                     files=project_files[project], files_saved=project_files_saved[project])
        try:
            reuse = job / "paused-files" if state.get("paused_batch") == batch["batch_id"] else None
            if labeling:
                calls = state["label_batch_calls"]
            else:
                calls = process_batch(options, raw, oda, tesseract, batch, template, directory, number, len(queue_list), log, remaining,
                                      pause_file=output / FILE_PAUSE_REQUEST, reuse=reuse)
            published = labeling and (directory / MARKER).is_file()
            if (options.proposed_labels or options.agents) and not published:
                state.pop("paused_batch", None)
                state.update(label_batch=batch["batch_id"], label_batch_calls=calls, status="running")
                save_json(checkpoint, state)
                if options.agents:
                    log_event(log, f"Chạy Agent Ollama cho lô {number}/{len(queue_list)}")
                    def agent_event(event):
                        stage = ROLES.get(event["role"], "Agent")
                        name = event["name"]
                        if event["member"]:
                            name += " → " + event["member"]
                        quota = event["limit"] or "∞"
                        line = (f"Lô {number}/{len(queue_list)} · AI đã lưu {event['saved']}/{event['total']} "
                                f"· {name} · {stage} · {event['message']} · {event['seconds']}s "
                                f"· Gọi {event['calls']}/{quota} · Cache {event['hits']}")
                        log_event(log, " ".join(line.splitlines()))
                        progress("agent", **event, stage=stage, batch=number, batches=len(queue_list))
                    done = run_agents(directory, output / FILE_PAUSE_REQUEST, options.agents,
                                      options.proposed_labels, notify=agent_event, total=batch["record_count"])
                else:
                    log_event(log, f"Đề xuất nhãn cho lô {number}/{len(queue_list)}: {batch['batch_id']}")
                    done = label_batch(directory, output / FILE_PAUSE_REQUEST)
                if not done:
                    if options.proposed_labels:
                        write_report(output, jobs, completed, batch["batch_id"])
                    return pause_job(output, job, jobs, completed, checkpoint, state, log)
                if options.proposed_labels:
                    write_report(output, jobs, completed | {batch["batch_id"]})
            if not options.no_content and not published and batch["processing_group"] != "anh-ocr" and (options.agents or batch["processing_group"] == "pdf"):
                from core.processing.ocr_review import export_clean_content
                export_clean_content(directory / "silver_filled.jsonl")
            for part in batch_folders(directory):
                silver = part / "silver_filled.jsonl"
                if options.aero and batch["processing_group"] in {"pdf", "archive"}:
                    from core.processing.ocr_review import (
                        export_aero_content, export_aero_search,
                        export_aero_unresolved)
                    base = part / "silver_base.jsonl"
                    if base.is_file():
                        final = export_aero_content(base)
                        unresolved = export_aero_unresolved(base)
                        search = export_aero_search(base)
                        log_event(log, f"AERO content: {final}")
                        log_event(log, f"AERO unresolved: {unresolved}")
                        log_event(log, f"AERO search: {search}")
                if not options.no_content and (options.proposed_labels or options.agents or batch["processing_group"] == "anh-ocr") and silver.stat().st_size:
                    for args, folder in ((["index", "build"], "search"), (["finalize"], "handoff")):
                        if (part / folder).exists():
                            retain_partial(output, part / folder)
                        # V4: search index nhận thêm aero_search.jsonl
                        # (verified + searchable, state riêng để xếp hạng).
                        extra = (["--aero-search",
                                  str(part / "aero_search.jsonl")]
                                 if args[0] == "index"
                                 and (part / "aero_search.jsonl").is_file()
                                 else [])
                        run_command([sys.executable, "-m", "silver_transfer", *args,
                                     "--silver", str(silver), "--raw-root", str(raw),
                                     "--out", str(part / folder), *extra], log, cwd=ENGINE)
                save_batch_errors(part)
            publish_batch(batch)
            if options.vlm_limit:
                remaining -= calls
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            if isinstance(error, subprocess.CalledProcessError) and error.returncode == PAUSED_EXIT_CODE:
                snapshot = job / "paused-files"
                snapshot.mkdir(exist_ok=True)
                if state.get("paused_batch") != batch["batch_id"]:
                    for name in ("silver_base.jsonl", "silver_filled.vlm-paused.jsonl", "vlm_paused_usage.json"):
                        (snapshot / name).unlink(missing_ok=True)
                for name in ("silver_base.jsonl", "silver_filled.vlm-paused.jsonl", "vlm_paused_usage.json"):
                    source_path = directory / name
                    if source_path.is_file():
                        shutil.copyfile(source_path, snapshot / name)
                state["paused_batch"] = batch["batch_id"]
                if queue:
                    queue.set_batch_status(batch_id, "PENDING")
                return pause_job(output, job, jobs, completed, checkpoint, state, log)
            # Spec §6: lô lỗi không được giết cả job — lỗi tạm thời được xếp lại
            # cuối pha (tối đa max_batch_retries lần); lỗi xác định hoặc hết lượt
            # thử ⇒ đánh dấu FAILED và chuyển sang lô tiếp theo.
            attempts = queue.batch_attempts(batch_id) if queue else 0
            max_retries = getattr(options, "max_batch_retries", 2)
            retryable = not isinstance(error, (FileNotFoundError, ValueError))
            if retryable and attempts < max_retries:
                if queue:
                    queue.bump_attempt(batch_id, error)
                log_event(log, f"Lô {batch_id} lỗi (lần {attempts + 1}/{max_retries + 1}), "
                               f"xếp lại cuối pha: {type(error).__name__}: {error}")
                queue_list.append((batch, template, directory, meta))
                summarize_errors(job, jobs, completed,
                                 stopped_batches=state.get("failed_details", ()))
                continue
            failed_ids.append(batch_id)
            if queue:
                queue.set_batch_status(batch_id, "FAILED", error=error)
            state["failed_batches"] = failed_ids
            state.setdefault("failed_details", []).append({
                "batch_id": batch_id, "file_path": str(template),
                "status": "BATCH_FAILED",
                "detail": f"Lô FAILED sau {attempts + 1} lần thử: {error}",
            })
            save_json(checkpoint, state)
            summarize_errors(job, jobs, completed, stopped_batches=state["failed_details"])
            if queue:
                progress("queue", **queue.stats())
            continue
        completed.add(batch_id)
        state.pop("label_batch", None)
        state.pop("label_batch_calls", None)
        state["completed_batches"].append(batch_id)
        if state.get("paused_batch") == batch_id:
            state.pop("paused_batch")
        save_json(checkpoint, state)
        if queue:
            queue.set_batch_status(batch_id, "COMPLETED", completed=True)
            progress("queue", **queue.stats())
        if options.proposed_labels or options.agents:
            (directory / "labels.input.jsonl").unlink(missing_ok=True)
        for part in batch_folders(directory):
            filled = part / "silver_filled.jsonl"
            progress("jsonl_saved", path=str(filled))
            if os.environ.get("SILVER_PROGRESS") != "1":
                continue
            with filled.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        emit_record("record_final", json.loads(line), path=filled)
        summarize_errors(job, jobs, completed, stopped_batches=state.get("failed_details", ()))
        if project:
            project_done[project] += 1
            project_files_saved[project] += matched
            progress("project", name=project, number=project_positions[project],
                     total=len(project_totals), done=project_done[project], batches=project_totals[project],
                     files=project_files[project], files_saved=project_files_saved[project])
            if project_done[project] == project_totals[project]:
                log_event(log, f"Hoàn tất dự án {project}: {project_done[project]} lô.")
    if (output / PAUSE_REQUEST).is_file() or (output / FILE_PAUSE_REQUEST).is_file():
        return pause_job(output, job, jobs, completed, checkpoint, state, log)
    test_mode = options.test_limit is not None
    target = output / "output.jsonl" if test_mode else (output / "upload_ready" if layout else job / "output.jsonl")
    progress("export", path=str(target))
    summarize_results(output, job, jobs, completed, state)
    summarize_errors(job, jobs, completed, stopped_batches=state.get("failed_details", ()))
    if uploader:
        (output / "upload_ready").mkdir(exist_ok=True)
        log_event(log, f"File tổng: {uploader.finish()}")
    from core.processing.archive_retry import save_report

    save_report(output, job / "output.jsonl")
    if failed_ids:
        state["failed_batches"] = failed_ids
        log_event(log, f"Hoàn tất kèm {len(failed_ids)} lô FAILED (chi tiết last_error trong "
                       f"queue.sqlite): {', '.join(failed_ids[:10])}{'…' if len(failed_ids) > 10 else ''}")
    if queue:
        progress("queue", **queue.stats())
    state["status"] = "complete"
    save_json(checkpoint, state)
    log_event(log, f"Hoàn tất: {output}")
    return 0


def summarize_results(output, job, jobs, completed, state, partial=None):
    summarize(job, jobs, completed, partial)
    if output != job and "test_limit" in state["settings"]:
        summarize(output, jobs, completed, partial)


def pause_job(output, job, jobs, completed, checkpoint, state, log):
    partial = None
    if state.get("paused_batch"):
        snapshot = job / "paused-files"
        vlm = snapshot / "silver_filled.vlm-paused.jsonl"
        partial = vlm if vlm.is_file() else snapshot / "silver_base.jsonl"
    summarize_results(output, job, jobs, completed, state, partial)
    summarize_errors(job, jobs, completed, stopped_batches=state.get("failed_details", ()))
    state["status"] = "paused"
    save_json(checkpoint, state)
    (output / PAUSE_REQUEST).unlink(missing_ok=True)
    (output / FILE_PAUSE_REQUEST).unlink(missing_ok=True)
    log_event(log, f"Đã tạm dừng sau khi lưu {len(completed)}/{len(jobs)} lô.")
    return PAUSED_EXIT_CODE


def split_template(options, output, source, raw, started, log):
    split = output / "templates"
    run_command([
        "node", str(ENGINE / "split_silver_template.mjs"), str(source), str(split),
        str(options.batch_size), options.server_uploaded_at or "-",
        started.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        str(raw),
    ], log)
    return split / "manifest.json"


def process_batch(options, raw, oda, tesseract, batch, template, directory, number, total, log, remaining,
                  *, pause_file, reuse=None):
    progress("batch", number=number, total=total, group=batch["processing_group"],
             project=batch.get("project"), files=batch["record_count"])
    group = batch["processing_group"]
    if getattr(options, "no_content", False):
        from core.source.pending_export import write_pending_batch
        write_pending_batch(template, directory, pause_file, reuse, raw, directory.parents[2] if not (options.template or options.manifest) else None)
        if options.similar_files:
            add_similar_files(directory, directory / "silver_filled.jsonl", log)
        return 0
    ai_budget_available = options.vlm and (options.vlm_limit == 0 or remaining > 0)
    if group == "anh-ocr":
        # Keep the historical route for existing manifests and checkpoints.
        directory.mkdir(parents=True, exist_ok=True)
        base = directory / "silver_base.jsonl"
        cmd = [sys.executable, "-m", "silver_transfer", "fill", "--image-captions",
               "--template", str(template), "--raw-root", str(raw), "--output", str(base),
               "--pause-file", str(pause_file)]
        if batch.get("upload_time_sources") == ["server_override"] and batch.get("uploaded_at"):
            cmd.extend(["--image-uploaded-at", batch["uploaded_at"]])
        if reuse and (reuse / base.name).is_file():
            cmd.extend(["--reuse-base", str(reuse / base.name)])
        action = "Mô tả ảnh bằng Qwen và SigLIP2" if llm_enabled() else "Ảnh chỉ lấy metadata (LLM tắt)"
        log_event(log, f"Lô {number}/{total} • {action}")
        run_command(cmd, log, cwd=ENGINE)
        shutil.copyfile(base, directory / "silver_filled.jsonl")
        return 0
    directory.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "run", "--template", str(template), "--raw-root", str(raw),
        "--out", str(directory), "--recover", "--auto-convert", "--index",
        "--pause-file", str(pause_file),
    ]
    if reuse:
        args.extend(["--reuse-base", str(reuse / "silver_base.jsonl")])
    if getattr(options, "pdf_semantic", False) and group == "pdf":
        args.append("--pdf-semantic")
        args.extend(["--pdf-semantic-mode",
                     str(getattr(options, "pdf_semantic_mode", "BALANCED"))])
        args.extend(["--pdf-semantic-model",
                     str(getattr(options, "pdf_semantic_model", "qwen3.5:4b"))])
        args.extend(["--pdf-verifier-model",
                     str(getattr(options, "pdf_verifier_model", "qwen3.5:9b"))])
        if getattr(options, "pdf_no_verify", False):
            args.append("--pdf-no-verify")
        if getattr(options, "pdf_retry_failed", False):
            args.append("--pdf-retry-failed")
    if getattr(options, "pdf_adaptive", False) and group == "pdf":
        args.append("--pdf-adaptive")
    if getattr(options, "word_adaptive", False) and group in WORD_GROUPS:
        args.append("--word-adaptive")
    if getattr(options, "ppt_adaptive", False) and group in PPT_GROUPS:
        args.append("--ppt-adaptive")
    # Text Adaptive không cần OCR: nhóm van-ban/nhat-ky-ky-thuat không vào
    # ocr_batch_groups và không nhận tham số tesseract/aero ở đây.
    if getattr(options, "text_adaptive", False) and group in TEXT_GROUPS:
        args.append("--text-adaptive")
    # Structured/Code/Markup/Config cũng không cần OCR (định dạng văn bản thuần).
    if getattr(options, "structured_adaptive", False) and group in STRUCTURED_GROUPS:
        args.append("--structured-adaptive")
    if oda:
        args.extend(["--oda-path", str(oda)])
    if getattr(options, "archive_temp_dir", None):
        args.extend(["--archive-temp-dir", str(options.archive_temp_dir)])
    if options.proposed_labels or options.agents:
        args.append("--defer-handoff")
    if ai_budget_available and not (options.agents and "spell" in options.agents["roles"]):
        args.extend([
            "--proofread-text", "--proofread-model", options.vlm_model,
            "--proofread-limit", str(remaining),
        ])
    if group in OCR_GROUPS or (getattr(options, "word_adaptive", False) and group in WORD_GROUPS) \
            or (getattr(options, "ppt_adaptive", False) and group in PPT_GROUPS):
        bundled = os.environ.get("SILVER_BUNDLED_RUNTIME") == "1"
        # PaddleOCR đã gỡ khỏi app (21/12/2026): legacy chỉ còn Tesseract;
        # ảnh/PDF đọc bằng AERO (detector VLM grounding) hoặc metadata-only.
        if tesseract:
            args.extend(["--ocr", "tesseract"])
        else:
            log_event(log, "Máy chưa có Tesseract. Tiếp tục đọc nội dung có sẵn và metadata.")
        if tesseract:
            args.extend(["--tesseract-path", str(tesseract), "--tesseract-languages", options.tesseract_languages])
        if options.llm_diacritic:
            os.environ["SILVER_OCR_LLM_DIACRITIC"] = "1"
            os.environ["SILVER_OCR_LLM_MODEL"] = options.llm_model
            os.environ["SILVER_OCR_LLM_LIMIT"] = str(options.llm_limit)
            os.environ["SILVER_OCR_LLM_AUDIT"] = str(directory / "llm_audit.jsonl")
        # Phase 11 — opt-in AERO cho subprocess OCR (bundled: không bao giờ V2, B9).
        if options.aero and not bundled:
            os.environ["SILVER_AERO_ENABLED"] = "1"
    log_event(log, f"Lô {number}/{total}: {batch['batch_id']} ({batch['record_count']} bản ghi)")
    run_command([sys.executable, "-m", "silver_transfer", *args], log, cwd=ENGINE)
    filled = directory / "silver_filled.jsonl"
    correction_report = json.loads(
        (directory / "text_correction_usage.json").read_text(encoding="utf-8")
    )
    correction_calls = correction_report.get("calls", 0)
    calls = correction_calls
    log_event(
        log,
        f"Rà soát chữ: nghi vấn {correction_report.get('flagged', 0)}, "
        f"đã sửa {correction_report.get('changed', 0)}, "
        f"AI {correction_calls} lượt, lỗi AI {correction_report.get('llm_errors', 0)}; "
        f"debug: {correction_report.get('debug_file')}"
    )
    if options.font_agents:
        font_report = directory / "font_report.jsonl"
        font_audit = directory / "font_repair_audit.jsonl"
        detect_usage = directory / "font_detect_usage.json"
        repair_usage = directory / "font_repair_usage.json"
        progress("font", target=str(filled))
        run_command([
            sys.executable, "-m", "core.ai.font_detect", "--silver", str(filled),
            "--out", str(font_report), "--model", options.font_model,
            "--usage", str(detect_usage),
        ], log, cwd=ENGINE)
        run_command([
            sys.executable, "-m", "core.ai.font_repair", "--silver", str(filled),
            "--report", str(font_report), "--audit", str(font_audit),
            "--in-place", "--usage", str(repair_usage),
        ], log, cwd=ENGINE)
        detect_info = json.loads(detect_usage.read_text(encoding="utf-8"))
        repair_info = json.loads(repair_usage.read_text(encoding="utf-8"))
        log_event(log,
                  f"Sửa font: nghi vấn {detect_info.get('chunks_suspect', 0)} chunk "
                  f"trong {detect_info.get('files_damaged', 0)}/{detect_info.get('files_scanned', 0)} file, "
                  f"đã khôi phục {repair_info.get('accepted', 0)} chunk, "
                  f"cờ xem lại {repair_info.get('rejected', 0)} chunk; "
                  f"debug: {font_audit}")
    if options.file_describe:
        describe_audit = directory / "file_describe_audit.jsonl"
        describe_usage = directory / "file_describe_usage.json"
        progress("describe", target=str(filled))
        run_command([
            sys.executable, "-m", "core.ai.file_describe", "--silver", str(filled),
            "--raw-root", str(raw), "--audit", str(describe_audit),
            "--in-place", "--usage", str(describe_usage),
            "--model", options.describe_model,
        ] + (["--oda-path", str(oda)] if oda else []), log, cwd=ENGINE)
        describe_info = json.loads(describe_usage.read_text(encoding="utf-8"))
        rejected = (describe_info.get("rejected_empty", 0)
                    + describe_info.get("rejected_grounding", 0)
                    + describe_info.get("rejected_mismatch", 0))
        flagged = describe_info.get("uncertain", 0) + describe_info.get("check_unavailable", 0)
        log_event(log,
                  f"Mô tả file: {describe_info.get('accepted', 0)}/{describe_info.get('records', 0)} "
                  f"record có detail mới, từ chối {rejected}, cờ {flagged}; "
                  f"debug: {describe_audit}")
    if options.semantic_review:
        semantic_audit = directory / "semantic_review_audit.jsonl"
        semantic_usage = directory / "semantic_review_usage.json"
        progress("semantic", target=str(filled))
        run_command([
            sys.executable, "-m", "core.ai.semantic_review", "--silver", str(filled),
            "--audit", str(directory / "llm_audit.jsonl"),
            "--corrections", str(directory / "text_corrections.json"),
            "--audit-out", str(semantic_audit),
            "--in-place", "--usage", str(semantic_usage),
            "--model", options.semantic_model,
        ], log, cwd=ENGINE)
        semantic_info = json.loads(semantic_usage.read_text(encoding="utf-8"))
        kept_total = (semantic_info.get("kept", 0)
                      + semantic_info.get("kept_low_confidence", 0)
                      + semantic_info.get("grounding_failed", 0))
        log_event(log,
                  f"Hiệu đính constrained: {semantic_info.get('applied_chunks', 0)}/"
                  f"{semantic_info.get('candidate_chunks', 0)} chunk bị cờ đã sửa, giữ nguyên "
                  f"{kept_total}, token hiếm có ứng viên "
                  f"{semantic_info.get('rare_tokens_seen', 0)}; debug: {semantic_audit}")
    if options.similar_files:
        add_similar_files(directory, filled, log)
    if options.proposed_labels or options.agents:
        from core.processing.ocr_review import separate_image_ocr_details

        separate_image_ocr_details(filled)
    if options.proposed_labels or options.agents:
        return calls
    log_event(log, f"Silver JSONL: {filled}")
    return calls


def add_similar_files(directory, filled, log):
    similar_usage = directory / "similar_files_usage.json"
    progress("similar", target=str(filled))
    run_command([
        sys.executable, "-m", "core.processing.similar_files",
        "--silver", str(filled), "--in-place", "--usage", str(similar_usage),
    ], log, cwd=ENGINE)
    similar_info = json.loads(similar_usage.read_text(encoding="utf-8"))
    log_event(log,
              f"File tương tự: {similar_info.get('records_with_similar', 0)}/"
              f"{similar_info.get('records', 0)} record có similar_files "
              f"trong {similar_info.get('folders', 0)} folder chung")


def restore_options(options):
    checkpoint = checkpoint_path(DATA, options.output.resolve())
    settings = json.loads(checkpoint.read_text(encoding="utf-8"))["settings"]
    options.no_content = settings.get("no_content", False)
    options.raw_root = Path(settings["raw_root"])
    options.template = Path(settings["source"]) if settings["source_mode"] == "template" else None
    options.manifest = Path(settings["source"]) if settings["source_mode"] == "manifest" else None
    options.project = settings["project"]
    options.test_limit = settings.get("test_limit")
    options.verify_source = options.verify_source or settings.get("verify_source", False)
    options.proposed_labels = settings.get("proposed_labels", False)
    options.agents = settings.get("agents")
    options.oda_path = Path(settings["oda"]) if settings["oda"] else None
    archive_temp_dir = settings.get("archive_temp_dir")
    options.archive_temp_dir = Path(archive_temp_dir) if archive_temp_dir else None
    cad_images_dir = settings.get("cad_images_dir")
    options.cad_images_dir = Path(cad_images_dir) if cad_images_dir else None
    options.export_ifc_elements = settings.get("export_ifc_elements", False)
    options.cad_unicode_debug = settings.get("cad_unicode_debug", False)
    options.tesseract_path = Path(settings["tesseract"]) if settings["tesseract"] else None
    options.tesseract_languages = settings["languages"]
    options.ocr_device = settings["ocr_device"]
    options.batch_size = settings["batch_size"]
    options.processing_group = settings["processing_group"]
    options.server_uploaded_at = settings["server_uploaded_at"]
    options.vlm = "vlm_model" in settings
    if options.vlm:
        options.vlm_model = settings["vlm_model"]
        options.vlm_limit = settings["vlm_limit"]
    options.llm_diacritic = "llm_model" in settings
    if options.llm_diacritic:
        options.llm_model = settings["llm_model"]
        options.llm_limit = settings["llm_limit"]
    options.aero = settings.get("aero", False)
    options.pdf_semantic = settings.get("pdf_semantic", False)
    options.pdf_semantic_mode = settings.get("pdf_semantic_mode", "BALANCED")
    options.pdf_semantic_model = settings.get("pdf_semantic_model", "qwen3.5:4b")
    options.pdf_verifier_model = settings.get("pdf_verifier_model", "qwen3.5:9b")
    options.pdf_no_verify = settings.get("pdf_no_verify", False)
    options.pdf_retry_failed = settings.get("pdf_retry_failed", False)
    options.pdf_adaptive = settings.get("pdf_adaptive", False)
    options.word_adaptive = settings.get("word_adaptive", False)
    options.ppt_adaptive = settings.get("ppt_adaptive", False)
    options.text_adaptive = settings.get("text_adaptive", False)
    options.structured_adaptive = settings.get("structured_adaptive", False)
    options.font_agents = settings.get("font_agents", False)
    if options.font_agents:
        options.font_model = settings["font_model"]
    options.file_describe = settings.get("file_describe", False)
    if options.file_describe:
        options.describe_model = settings["describe_model"]
    options.semantic_review = settings.get("semantic_review", False)
    if options.semantic_review:
        options.semantic_model = settings["semantic_model"]
    options.similar_files = settings.get("similar_files", False)
    options.no_priority_queue = settings.get("no_priority_queue", False)
    options.defer_after_priority = settings.get("defer_after_priority", "P3")
    options.max_batch_retries = settings.get("max_batch_retries", 2)
    options.preflight_brackets = tuple(settings.get("preflight_brackets", (10, 50, 100)))
    options.preflight_p5_pages = settings.get("preflight_p5_pages", 400)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-content", action="store_true", help="Giữ template PENDING và bỏ qua bộ đọc nội dung")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--template", type=Path)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--project", help="Quét thư mục gốc với mã dự án này.")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-partial-zip", action="store_true")
    parser.add_argument("--verify-source", action="store_true", help="Check source SHA-256 before and after processing.")
    parser.add_argument("--proposed-labels", action="store_true")
    parser.add_argument("--agents", nargs="+", choices=list(ROLES))
    parser.add_argument("--agent-model", default=DEFAULT_MODEL)
    parser.add_argument("--agent-limit", type=int, default=500)
    parser.add_argument("--oda-path", type=Path)
    parser.add_argument("--archive-temp-dir", type=Path)
    parser.add_argument("--cad-images-dir", type=Path)
    parser.add_argument("--export-ifc-elements", action="store_true")
    parser.add_argument("--cad-unicode-debug", action="store_true",
                        help="Chuyển text CAD đủ điều kiện sang Unicode, lưu bản DXF và bộ debug riêng.")
    parser.add_argument("--tesseract-path", type=Path)
    parser.add_argument("--tesseract-languages", default="vie+eng")
    parser.add_argument("--processing-group")
    parser.add_argument("--server-uploaded-at")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--test-limit", type=int, help="Chỉ xuất JSONL kiểm tra. Dùng 0 để đọc toàn bộ tệp.")
    parser.add_argument("--ocr-device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--vlm", action="store_true")
    parser.add_argument("--vlm-model", default=DEFAULT_MODEL)
    parser.add_argument("--vlm-limit", type=int, default=30)
    parser.add_argument("--llm-diacritic", action="store_true",
                        help="Hai lượt LLM gán dấu và tìm chữ khuyết cho chữ OCR của ảnh qua Ollama local.")
    parser.add_argument("--llm-model", default="qwen3.5:4b")
    parser.add_argument("--llm-limit", type=int, default=0,
                        help="Hạn mức lượt gọi Ollama mỗi lô (0 = không giới hạn).")
    parser.add_argument("--pdf-semantic", action="store_true",
                        help="Bật PDF Semantic Extraction (VLM cục bộ) cho trang scan "
                             "của PDF trong nhóm lô pdf; trang native text giữ nguyên "
                             "đường đọc cũ, không OCR trang scan hai lần.")
    parser.add_argument("--pdf-semantic-mode", default="BALANCED",
                        choices=("FAST", "BALANCED", "HIGH_ACCURACY"),
                        help="Độ chính xác trích xuất PDF scan.")
    parser.add_argument("--pdf-semantic-model", default="qwen3.5:4b",
                        help="Model VLM đọc trang scan PDF.")
    parser.add_argument("--pdf-verifier-model", default="qwen3.5:9b",
                        help="Model kiểm chứng trường critical của PDF scan.")
    parser.add_argument("--pdf-no-verify", action="store_true",
                        help="Không kiểm chứng trường critical PDF scan bằng model thứ hai.")
    parser.add_argument("--pdf-retry-failed", action="store_true",
                        help="Chạy lại các trang PDF scan FAILED/PARTIAL khi resume.")
    parser.add_argument("--pdf-adaptive", action="store_true",
                        help="Bật PDF Adaptive Extraction (nhẹ, offline, không VLM) cho lô pdf: "
                             "routing từng trang (native/OCR/hybrid/vector/blank) và "
                             "full/semantic extraction xác định. Không dùng chung với --pdf-semantic.")
    parser.add_argument("--word-adaptive", action="store_true",
                        help="Bật Word Adaptive Extraction (nhẹ, offline, deterministic) cho lô "
                              "word-docx/word-doc-chuyen-doi: trích xuất theo thứ tự tài liệu "
                              "(đoạn, bảng, ảnh/OCR, textbox, chú thích, header/footer) và "
                              "full/semantic extraction xác định. .doc cũ cần LibreOffice installed.")
    parser.add_argument("--ppt-adaptive", action="store_true",
                        help="Bật PowerPoint Adaptive Extraction (nhẹ, offline, deterministic) cho lô "
                               "slide-pptx: trích xuất theo từng slide (tiêu đề, chữ, bảng, biểu đồ, "
                               "nhóm hình, ảnh/OCR, SmartArt, ghi chú diễn giả) và full/semantic "
                               "extraction xác định. .ppt cũ cần LibreOffice installed.")
    parser.add_argument("--text-adaptive", action="store_true",
                        help="Bật Text Adaptive Extraction (nhẹ, offline, deterministic) cho lô "
                              "van-ban/nhat-ky-ky-thuat: FULL extraction giữ nguyên văn cho tệp "
                              "ngắn (≤30000 ký tự đã giải mã), PROFILE có chọn lọc cho tệp dài "
                              "(event/log, chẩn đoán, bảng, tham số, trạng thái, stack trace). "
                              "Áp dụng .txt .log .slog .tlog .err .wrn .lst; không OCR/LLM.")
    parser.add_argument("--structured-adaptive", action="store_true",
                        help="Bật Structured/Code/Markup/Config Adaptive Extraction (nhẹ, offline, "
                              "deterministic, không thực thi code/SQL) cho lô van-ban/nhat-ky-ky-thuat: "
                              "FULL extraction cho tệp ngắn (≤30000 ký tự), profile thành phần quá lớn, "
                              "SEMANTIC extractive cho tệp dài; che giá trị nhạy cảm trước khi ghi. "
                              "Áp dụng .json .xml .yaml .sql .html .css .py .js .c .sh .ini .toml ...")
    parser.add_argument("--aero", action="store_true",
                        help="Bật OCR engine AERO (V2) cho ảnh và trang PDF cần OCR qua seam compat "
                             "(SILVER_AERO_ENABLED=1 trong subprocess); mặc định TẮT — "
                             "legacy vẫn là đường chuẩn. Bundled runtime không bao giờ V2.")
    parser.add_argument("--font-agents", action="store_true",
                        help="Hai agent font: dò chữ hỏng bảng mã cũ (VNI/TCVN3/SHX) "
                             "và khôi phục về Unicode NFC sau mỗi lô.")
    parser.add_argument("--font-model", default=DEFAULT_MODEL,
                        help="Model Ollama cho phần bảng mã chưa dứt điểm (mặc định %(default)s).")
    parser.add_argument("--file-describe", action="store_true",
                        help="Agent mô tả file: ghi mô tả 'file này là gì' vào detail từng record, "
                             "kèm lượt check bằng model.")
    parser.add_argument("--describe-model", default=DEFAULT_MODEL,
                        help="Model mô tả và kiểm chứng file (mặc định %(default)s).")
    parser.add_argument("--semantic-review", action="store_true",
                        help="Agent rà ngữ nghĩa: thẩm định các chunk OCR bị cờ "
                             "(edge/conflict/vetoed-terms, manual review) và chỉ áp khi chắc chắn.")
    parser.add_argument("--semantic-model", default=DEFAULT_MODEL,
                        help="Model rà ngữ nghĩa (mặc định %(default)s).")
    parser.add_argument("--similar-files", action="store_true",
                        help="Tìm các file tương tự cùng folder (so khớp tất định tên "
                             "và đuôi file, không dùng model) và ghi vào trường similar_files.")
    parser.add_argument("--no-priority-queue", action="store_true",
                        help="Tắt hàng đợi ưu tiên: xử lý lô theo thứ tự manifest như trước "
                             "và bỏ qua preflight ước lượng chi phí.")
    parser.add_argument("--defer-after-priority", default="P3", choices=sorted(PRIORITY_RANK),
                        help="Lô nặng hơn mức này bị hoãn sang pha sau (mặc định P3: "
                             "P0–P3 trước, P4–P5 sau).")
    parser.add_argument("--max-batch-retries", type=int, default=2,
                        help="Số lần chạy lại tối đa của lô lỗi (retryable) trước khi "
                             "đánh dấu FAILED và chuyển sang job tiếp theo (mặc định 2).")
    parser.add_argument("--preflight-brackets", default="10,50,100",
                        help="Ba ngưỡng trang scan cho P1/P2/P3/P4, phân tách dấu phẩy.")
    parser.add_argument("--preflight-p5-pages", type=int, default=400,
                        help="Ước lượng vượt số trang OCR này ⇒ P5 (cực nặng).")
    options = parser.parse_args(argv)
    try:
        brackets = tuple(int(part) for part in options.preflight_brackets.split(",") if part.strip())
        if len(brackets) != 3 or list(brackets) != sorted(brackets) or min(brackets) < 1:
            raise ValueError
        options.preflight_brackets = brackets
    except ValueError:
        parser.error("--preflight-brackets phải là 3 số nguyên tăng dần, ví dụ 10,50,100")
    if options.max_batch_retries < 0:
        parser.error("--max-batch-retries phải từ 0 trở lên")
    if options.preflight_p5_pages < 1:
        parser.error("--preflight-p5-pages phải từ 1 trở lên")
    if options.agent_limit < 0:
        parser.error("--agent-limit phải từ 0 trở lên")
    if options.agents:
        options.proposed_labels |= "labels" in options.agents
        options.agents = dict(roles=options.agents, model=options.agent_model, limit=options.agent_limit)
    if options.retry_partial_zip:
        if not options.output or options.resume:
            parser.error("--retry-partial-zip cần --output của job đã hoàn tất.")
        try:
            retry_partial_zip(options)
            return 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Lỗi xử lý tiếp ZIP: {error}", file=sys.stderr)
            return 1
    if options.vlm_limit < 0:
        parser.error("--vlm-limit phải từ 0 trở lên. Dùng 0 để xử lý tất cả ảnh đủ điều kiện.")
    if options.llm_limit < 0:
        parser.error("--llm-limit phải từ 0 trở lên. Dùng 0 để không giới hạn lượt gọi.")
    if options.resume and not options.output:
        parser.error("--resume cần --output trỏ đến thư mục job hiện có.")
    if options.resume and not (options.raw_root or options.template or options.manifest or options.project):
        try:
            restore_options(options)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"Không đọc được cấu hình job đã lưu: {error}")
    if not options.raw_root or not (options.template or options.manifest or options.project or options.no_content):
        parser.error("Cần --raw-root và một trong --template, --manifest hoặc --project.")
    if options.project and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", options.project):
        parser.error("Mã dự án chỉ dùng chữ thường, số, dấu gạch ngang hoặc gạch dưới.")
    if not 1 <= options.batch_size <= 5000:
        parser.error("--batch-size phải từ 1 đến 5000.")
    if options.test_limit is not None and (not options.project or options.test_limit < 0):
        parser.error("--test-limit cần --project và số tệp từ 0 trở lên.")
    if options.manifest and options.server_uploaded_at:
        parser.error("--server-uploaded-at chỉ dùng với --template.")
    try:
        return run(options)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"Lỗi quy trình Silver: {error}", file=sys.stderr)
        return 1


def retry_partial_zip(options):
    from core.ocr.ocr_router import open_ocr
    from core.processing.archive_retry import retry

    output = options.output.resolve(strict=True)
    chosen_temp = options.archive_temp_dir
    restore_options(options)
    raw = resolve_share(options.raw_root) if str(options.raw_root).startswith("\\\\") else options.raw_root.resolve(strict=True)
    guard_destination(output, raw, inspect_existing=True)
    guard_destination(checkpoint_path(DATA, output).parent, raw, inspect_existing=True)
    guard_destination(DEFAULT_JOB_TEMP_DIR, raw, inspect_existing=True)
    guard_destination(DATA / "cache", raw, inspect_existing=True)
    with lock_job(output):
        checkpoint = checkpoint_path(DATA, output)
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["status"] != "complete":
            raise ValueError("Hoàn tất job trước khi xử lý tiếp ZIP PARTIAL.")
        archive_temp = chosen_temp or options.archive_temp_dir
        if archive_temp:
            archive_temp = archive_temp.resolve(strict=True)
            guard_destination(archive_temp, raw)
            if not archive_temp.is_dir():
                raise ValueError(f"Thư mục giải nén tạm không hợp lệ: {archive_temp}")
        scratch_root = DEFAULT_JOB_TEMP_DIR
        scratch_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="silver-zip-retry-", dir=scratch_root) as scratch:
            with job_environment(scratch, DATA / "cache"):
                bundled = os.environ.get("SILVER_BUNDLED_RUNTIME") == "1"
                ocr = None
                if not bundled or options.tesseract_path:
                    # PaddleOCR đã gỡ khỏi app (21/12/2026) — legacy chỉ còn Tesseract.
                    ocr = open_ocr("tesseract", 0.85, options.ocr_device,
                                   tesseract_path=options.tesseract_path,
                                   tesseract_languages=options.tesseract_languages)
                with verify_source(raw, output / "source_integrity_retry.json", options.verify_source):
                    retry(output, checkpoint.parent / "output.jsonl", raw, ocr,
                          oda_path=options.oda_path, archive_temp_dir=archive_temp or Path(scratch))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
