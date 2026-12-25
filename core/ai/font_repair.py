"""Agent font 2: đọc font_report của Agent 1 và chỉ khôi phục các chunk nghi
hỏng về Unicode NFC, theo đúng trình tự font-only của clean_silver:
_cad_recover (kèm gợi ý title) -> _source_repair (bảng mã đã xác thực) -> cổng
_safe_change. Bảo đảm chỉ sửa font/mã hoá, không sửa nội dung: số, mã kỹ thuật
và số dòng phải bất biến; dấu hiệu hỏng còn sót thì giữ nguyên văn bản cũ,
đánh dấu font_unresolved và ghi marker [unresolved] cuối nội dung chunk
(quyết định user 25/12/2026) để con người review.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from core.ai.font_detect import _damage_markers
from core.processing.text_correction import (
    _BUILDING_TERMS,
    _TCVN_SIGNAL,
    _cad_recover,
    _has_legacy_cad_glyphs,
    _safe_change,
    _source_repair,
    _suspicious_legacy_cad_words,
    repair_mojibake,
)
from core.processing.unicode_normalizer import nfc

_CAD_FORMAT = re.compile(r"%%[uUoOkK]")
_CAD_EXTENSIONS = {".dwg", ".dxf"}
# Sửa một phần nguy hiểm hơn giữ nguyên: còn dấu hiệu hỏng nào trong nhóm này
# thì từ chối, giống cổng blocked_issues của clean_silver (thêm hai marker riêng).
_BLOCKED_REJECT = {
    "possible_font_mapping", "possible_pdf_glyph_mapping", "possible_legacy_font",
    "possible_halfwidth_text", "mojibake", "control_characters",
    "replacement_character", "tcvn3_signal", "shx_tone_runs",
}
# Ký tự chỉ xuất hiện trong TCVN3 mà không phải chữ Việt hợp lệ; còn sót sau
# khi sửa nghĩa là bản sửa chưa trọn -> giữ nguyên văn. Ô/Ê loại trừ vì hợp lệ
# trong tiếng Việt; Ø là ký hiệu đường kính nên không thuộc nhóm này.
_TCVN3_RESIDUE = frozenset("ÕÖÝÞÆÇÏÑäåæçïñõøö÷üþ«»¬­¨¼½µ¸¶·¹®§")
_SAMPLE_CHARS = 160


def _is_cad_chunk(stage, provenance, extension):
    return (stage == "cad_dxf"
            or (stage == "auto-convert" and extension in _CAD_EXTENSIONS)
            or bool(provenance.get("cad_font")))


def _chunk_extension(record, provenance):
    if provenance.get("archive_member"):
        return str(provenance.get("member_extension")
                   or Path(str(provenance["archive_member"])).suffix.casefold())
    return Path(str(record.get("file_name") or "")).suffix.casefold()


def _markers(text):
    return _damage_markers(text, repair_mojibake(text)[0])


def _repair_chunk(chunk, entry, suspect, extension):
    """Thử khôi phục font-only cho một chunk nghi hỏng.

    Trả về (decision, info, candidate) với decision là accepted/rejected/
    noop/noop_clean/skipped/stale; candidate là văn bản đầy đủ khi accepted,
    None otherwise. info chỉ chứa dữ liệu rút gọn cho audit.
    """
    raw = chunk.get("content")
    if not isinstance(raw, str):
        return "noop", {}, None
    sample = suspect.get("sample")
    if isinstance(sample, str) and sample and not raw.startswith(sample):
        # File đã đổi từ lúc Agent 1 quét; không đoán theo report cũ.
        return "stale", {}, None
    encoding = entry.get("encoding")
    evidence = entry.get("encoding_evidence")
    markers = _markers(raw)
    if not markers:
        return "noop_clean", {}, None
    if not encoding:
        return "skipped", {"reason": "no_encoding", "markers": markers}, None
    provenance = chunk.get("provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    stage = provenance.get("stage")
    is_cad = _is_cad_chunk(stage, provenance, extension)
    baseline = nfc(raw)
    if is_cad:
        baseline = _CAD_FORMAT.sub("", baseline)
    if is_cad and not provenance.get("verified_glyph_map"):
        cad = provenance.get("cad_font")
        cad = cad if isinstance(cad, dict) else {}
        font = str(cad.get("font") or "")
        title = str(chunk.get("section_title") or "")
        if encoding == "shx_bigfont" and "vn_vni" not in title.casefold():
            title += " vn_vni.shx"
        if font and f"font={font}" not in title:
            # section_title thực tế ("Drawing text | style | font") không có
            # tiền tố "font=" mà các nhánh VNI/TCVN3 của _cad_recover cần;
            # bổ sung tên font thật để nhánh bật theo tên thay vì đoán.
            title += f" font={font}"
        baseline = _cad_recover(baseline, title)
    prov = dict(provenance)
    if encoding in {"vni", "tcvn3"} and not prov.get("verified_encoding"):
        prov["verified_encoding"] = encoding
    candidate, rules, _diagnostics = _source_repair(baseline, prov)
    if baseline != nfc(raw):
        rules.insert(0, "cad_legacy_runs")
    if nfc(raw) != raw:
        rules.insert(0, "Unicode NFC normalization")
    info = {"encoding": encoding, "evidence": evidence,
            "confidence": entry.get("confidence"), "markers_before": markers}
    if candidate == raw:
        return "noop", info, None
    residual = _markers(candidate)
    info["markers_after"] = residual
    reason = None
    if not _safe_change(baseline, candidate, is_cad):
        reason = "unsafe_change"
    elif residual and _BLOCKED_REJECT.intersection(residual):
        reason = "blocked_remaining:" + ",".join(sorted(_BLOCKED_REJECT.intersection(residual)))
    elif len(residual) >= len(markers):
        reason = "residual_markers"
    elif encoding in {"vni", "tcvn3"} and (
            _suspicious_legacy_cad_words(candidate)
            or _TCVN3_RESIDUE.intersection(candidate)):
        # Bản sửa còn sót ký tự bảng mã cũ nghĩa là mới khôi phục một phần.
        reason = "residual_legacy"
    elif evidence == "llm" and (
            (encoding == "vni" and _has_legacy_cad_glyphs(repair_mojibake(candidate)[0]))
            or (encoding == "tcvn3" and _TCVN_SIGNAL.search(candidate))):
        reason = "family_signal_remain"
    elif any(term in raw and candidate.count(term) < raw.count(term)
             for term in _BUILDING_TERMS):
        reason = "term_lost"
    if reason is not None:
        info["reason"] = reason
        return "rejected", info, None
    info["rules"] = rules
    info["before"] = raw[:_SAMPLE_CHARS]
    info["after"] = candidate[:_SAMPLE_CHARS]
    return "accepted", info, candidate


_UNRESOLVED_MARKER = "[unresolved]"


def _mark_unresolved(chunk):
    """Quyết định user 25/12/2026: font không sửa được thì ngoài cờ provenance,
    ghi marker nhìn thấy được ở cuối nội dung chunk. Idempotent — chạy lại
    không nhân đôi marker."""
    content = chunk.get("content")
    if isinstance(content, str) and _UNRESOLVED_MARKER not in content:
        chunk["content"] = content.rstrip("\n") + "\n" + _UNRESOLVED_MARKER


def _apply_chunk(chunk, decision, info, candidate):
    """Ghi kết quả vào chunk: accepted đổi content; rejected/skipped (không
    sửa được) đánh dấu review + marker [unresolved] cuối nội dung."""
    provenance = chunk.get("provenance")
    if not isinstance(provenance, dict):
        provenance = {}
        chunk["provenance"] = provenance
    if decision == "accepted":
        provenance["font_repaired"] = {
            "from": info.get("encoding"),
            "to": "unicode-nfc",
            "evidence": info.get("evidence"),
            "confidence": info.get("confidence"),
            "rules": info.get("rules", []),
            "markers_before": info.get("markers_before", []),
            "markers_after": info.get("markers_after", []),
        }
        chunk["content"] = nfc(candidate)
        return True
    if decision == "rejected":
        provenance["needs_review"] = "font_unresolved"
        provenance["font_unresolved"] = {
            "encoding": info.get("encoding"),
            "evidence": info.get("evidence"),
            "reason": info.get("reason"),
            "markers": info.get("markers_before", []),
            "residual": info.get("markers_after", []),
        }
        _mark_unresolved(chunk)
    elif decision == "skipped":
        _mark_unresolved(chunk)
    return False


def _index_entries(report_path):
    """Nạp font_report; tra cứu theo file_path, dự phòng theo file_name duy nhất."""
    entries = []
    with report_path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                entries.append(json.loads(line))
    by_path = {}
    by_name = {}
    for entry in entries:
        path = entry.get("file")
        name = entry.get("file_name")
        if path:
            by_path[str(path)] = entry
        if name:
            by_name.setdefault(str(name), []).append(entry)
    return by_path, by_name


def repair_fonts(silver, report, *, audit_path=None, output_path=None):
    """Sửa các chunk nghi hỏng theo report; output_path None là ghi tại chỗ."""
    silver = Path(silver)
    report = Path(report)
    by_path, by_name = _index_entries(report)
    target = Path(output_path) if output_path is not None else silver
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target.with_suffix(target.suffix + ".repairing.tmp")
    # Khởi tạo trước để summary luôn có đủ key, kể cả khi bằng 0.
    counts = Counter(dict.fromkeys((
        "records", "records_invalid", "files_matched", "files_unmatched",
        "ambiguous_name", "suspect_index_invalid",
        "accepted", "rejected", "noop", "noop_clean", "skipped", "stale"), 0))
    audit_stream = None
    if audit_path is not None:
        audit_path = Path(audit_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_stream = audit_path.open("a", encoding="utf8", newline="\n")

    def audit(item):
        if audit_stream is not None:
            print(json.dumps(item, ensure_ascii=False), file=audit_stream)

    try:
        with silver.open(encoding="utf-8-sig") as source, \
                temp_path.open("w", encoding="utf8", newline="\n") as output:
            for line in source:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    output.write(line if line.endswith("\n") else line + "\n")
                    counts["records_invalid"] += 1
                    continue
                counts["records"] += 1
                file_path = str(record.get("file_path") or "")
                file_name = str(record.get("file_name") or "")
                entry = by_path.get(file_path)
                if entry is None and file_name:
                    matches = by_name.get(file_name, [])
                    if len(matches) == 1:
                        entry = matches[0]
                    elif len(matches) > 1:
                        entry = None
                        counts["ambiguous_name"] += 1
                if entry is None:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts["files_unmatched"] += 1
                    continue
                counts["files_matched"] += 1
                suspects = [item for item in (entry.get("suspects") or [])
                            if isinstance(item, dict)]
                chunks = [chunk for chunk in (record.get("chunks") or [])
                          if isinstance(chunk, dict)]
                extension = ""
                for suspect in suspects:
                    index = suspect.get("index")
                    if not isinstance(index, int) or not 0 <= index < len(chunks):
                        counts["suspect_index_invalid"] += 1
                        continue
                    chunk = chunks[index]
                    extension = extension or _chunk_extension(record, chunk.get("provenance")
                                                              if isinstance(chunk.get("provenance"), dict) else {})
                    decision, info, candidate = _repair_chunk(
                        chunk, entry, suspect, extension)
                    counts[decision] += 1
                    _apply_chunk(chunk, decision, info, candidate)
                    audit({"file": entry.get("file"), "file_name": entry.get("file_name"),
                           "chunk_no": chunk.get("chunk_no"), "index": index,
                           "decision": decision, **info})
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if audit_stream is not None:
            audit_stream.close()
    temp_path.replace(target)
    return {
        "source_file": str(silver),
        "output_file": str(target),
        "report_file": str(report),
        "audit_file": str(audit_path) if audit_path else None,
        **dict(sorted(counts.items())),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Agent font 2: khôi phục chunk nghi hỏng font về Unicode NFC "
                    "theo font_report; chỉ sửa font, giữ nguyên nội dung.")
    parser.add_argument("--silver", required=True, type=Path,
                        help="Silver JSONL cần sửa")
    parser.add_argument("--report", required=True, type=Path,
                        help="font_report.jsonl do Agent 1 tạo")
    parser.add_argument("--audit", required=True, type=Path,
                        help="font_repair_audit.jsonl (mở rộng thêm)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--in-place", action="store_true",
                       help="Ghi trực tiếp vào Silver (atomic temp+replace)")
    group.add_argument("--out", type=Path,
                       help="Ghi bản sao đã sửa, giữ nguyên file nguồn")
    parser.add_argument("--usage", type=Path,
                        help="Ghi tóm tắt ra tệp JSON cho pipeline đọc")
    args = parser.parse_args()
    summary = repair_fonts(
        args.silver.resolve(strict=True), args.report.resolve(strict=True),
        audit_path=args.audit.resolve(),
        output_path=None if args.in_place else args.out.resolve())
    if args.usage:
        args.usage.parent.mkdir(parents=True, exist_ok=True)
        args.usage.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))