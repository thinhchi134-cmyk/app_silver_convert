"""Local construction phase hypotheses from independently observed visual cues."""
import re

# Stage, proposed work, physical context, corroborating operation or assembly.
RULES = [
    ("chuẩn bị mặt bằng", "san nền",
     r"mặt bằng|bãi đất|nền đất", r"san lấp|san gạt|lu lèn|đầm nền|ủi đất"),
    ("thi công đất", "đào đất",
     r"máy xúc|máy đào|gầu xúc|gầu đào", r"hố đào|hố đất|vách đất|rãnh đào|đang đào đất|xúc đất lên"),
    ("thi công nền móng", "thi công cọc",
     r"cọc bê tông|cọc thép|lồng thép cọc|ống vách", r"ép cọc|đóng cọc|khoan cọc|máy ép cọc|máy khoan cọc"),
    ("thi công nền móng", "thi công phần móng",
     r"hố móng|đài (?:cọc|móng)|giằng móng|móng (?:đơn|băng|bè)|đầu cọc",
     r"thép chờ|lồng thép|cốt thép|đổ bê tông|cốp pha|ván khuôn|đào móng"),
    ("thi công phần ngầm", "thi công kết cấu tầng hầm",
     r"vách hầm|tường vây|sàn hầm|vách tầng hầm",
     r"hệ chống ngang|thanh chống ngang|lắp dựng cốp pha|buộc thép|đổ bê tông"),
    ("thi công kết cấu", "thi công cột hoặc vách",
     r"cốt thép cột|lồng thép cột|thép vách|cốp pha cột|ván khuôn cột",
     r"thép đai|đai thép|buộc thép|ghép cốp pha|đổ bê tông"),
    ("thi công kết cấu", "thi công sàn",
     r"cốp pha sàn|ván khuôn sàn|sàn trên cao|sàn bê tông|dầm sàn|cốt thép sàn|thép sàn|hệ chống sàn",
     r"lưới thép|thép đan|thép bố trí dạng lưới|đan thép|buộc thép|đổ bê tông|cây chống|chống sàn|lắp dựng cốp pha"),
    ("thi công kết cấu", "lắp dựng khung thép",
     r"vì kèo thép|dầm thép|cột thép hình|khung thép hình",
     r"cẩu lắp|siết bu lông|hàn liên kết|lắp dựng khung"),
    ("xây thô", "xây tường",
     r"tường gạch|hàng gạch|khối xây", r"xây gạch|xếp gạch|xây tường|trải vữa|miết mạch"),
    ("lắp đặt cơ điện (MEP)", "lắp đặt hệ thống kỹ thuật",
     r"ống gió|máng cáp|thang cáp|tủ điện|ống cấp nước|ống thoát nước|ống luồn dây",
     r"kéo dây|đấu nối|lắp ống|treo ống|lắp đặt ống|lắp máng|đi dây|lắp tủ điện"),
    ("chống thấm", "xử lý bề mặt chống thấm",
     r"sàn mái|sân thượng|vách hầm|sàn vệ sinh|chân tường",
     r"khò màng|dán màng chống thấm|quét chống thấm|phủ chống thấm"),
    ("hoàn thiện", "thi công hoàn thiện",
     r"tường|trần|nền|sàn|vách|mặt tiền",
     r"(?:lăn|quét|phun) sơn|sơn (?:tường|trần)|(?:ốp|lát) (?:gạch|đá)|trát tường|bả (?:matit|mastic|tường)|lắp (?:đặt )?trần thạch cao"),
    ("thi công hạ tầng và cảnh quan", "làm đường hoặc cảnh quan",
     r"vỉa hè|lòng đường|bồn cây|lối đi ngoài trời",
     r"rải nhựa|lát vỉa hè|trồng cây|trải cỏ|lắp bó vỉa"),
]


def infer_work(accepted):
    fields = {k: v["value"].casefold() for k, v in accepted.items()
              if k not in ("shot_scale", "camera_angle", "visible_defects")}
    candidates = []
    for phase, work, context, indicator in RULES:
        def matches(pattern):
            return [k for k, value in fields.items()
                    if re.search(r"\b(?:" + pattern + r")\b", value)]

        pair = next(([a, b] for a in matches(context) for b in matches(indicator)
                     if fields[a] not in fields[b] and fields[b] not in fields[a]), None)
        if not pair and phase == "thi công đất":
            for key in matches(context):
                evidence = accepted[key]["evidence"].casefold()
                if (re.search(r"gầu.{0,45}(?:trong|dưới|sát) (?:một )?hố (?:đất|sâu|đào)", evidence)
                        and not re.search(r"không|có vẻ|có thể|dường như", evidence)):
                    candidates.append(dict(phase=phase, value=work, source="inferred",
                                           based_on=[key], evidence=evidence))
                    break
        if pair:
            candidates.append(dict(phase=phase, value=work, source="inferred", based_on=pair))
    return candidates[0] if len(candidates) == 1 else None


def render_caption(sentences, work):
    parts = list(sentences)
    if work:
        phase, task = work["phase"], work["value"]
        extra = "" if task == phase else f" ({task})"
        parts.append(f"Khu vực trong ảnh có thể đang ở giai đoạn {phase}{extra}.")
    return " ".join(parts) or "Chưa đủ căn cứ để mô tả ảnh."

