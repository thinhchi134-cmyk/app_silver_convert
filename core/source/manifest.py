"""Đọc manifest Silver và kiểm tra đường dẫn từng lô."""

import json
import re


PROJECT_CHUNK = re.compile(
    r"[a-z0-9][a-z0-9_-]*/([a-z0-9][a-z0-9-]*)_[0-9]{8}T[0-9]{9}Z/chunk-[0-9]{3,}"
)
RESERVED = re.compile(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", re.IGNORECASE)


def read_jobs(manifest, output, selected_group):
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    layout = data.get("layout_version") == 2
    jobs = []
    ids, directories = set(), set()
    for batch in data["batches"]:
        group = batch["processing_group"]
        if selected_group and group.casefold() != selected_group.casefold():
            continue
        batch_id = batch["batch_id"]
        name = batch.get("output_dir", "") if layout else batch_id
        template_name = batch["template_file"]
        if layout:
            match = PROJECT_CHUNK.fullmatch(name)
            count = batch["record_count"]
            valid = (
                match and match[1] == group and batch_id == name.replace("/", ":")
                and template_name == f"{name}.jsonl"
                and not any(RESERVED.fullmatch(part) for part in name.split("/"))
                and type(count) is int and 1 <= count <= 5000
            )
        else:
            valid = (
                re.fullmatch(r"[a-z0-9][a-z0-9-]*-part-[0-9]+", batch_id, re.IGNORECASE)
                and template_name == f"{batch_id}.jsonl"
            )
            if group == "anh-ocr":
                name = re.sub(r"^anh-ocr(?=-part-)", "anh-raster", name, flags=re.IGNORECASE)
        if not valid:
            raise ValueError(f"Lô không hợp lệ: {batch_id}")
        if batch_id.casefold() in ids or name.casefold() in directories:
            raise ValueError(f"Lô hoặc thư mục bị trùng: {batch_id}")
        ids.add(batch_id.casefold())
        directories.add(name.casefold())
        template = (manifest.parent / template_name).resolve(strict=True)
        if not template.is_relative_to(manifest.parent) or not template.is_file():
            raise ValueError(f"Template lô không hợp lệ: {template}")
        jobs.append((batch, template, output / name))
    if not jobs:
        raise ValueError(f"Không có lô phù hợp trong {manifest}")
    if layout:
        # Giữ thứ tự loại và chunk trong một dự án, xử lý hết dự án trước khi chuyển.
        jobs.sort(key=lambda job: job[0]["output_dir"].split("/", 1)[0])
    return layout, jobs
