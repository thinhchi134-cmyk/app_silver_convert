"""Conservative Vietnamese phrase completion for final OCR text."""
import re
import unicodedata

from .line_review import plain


# Canonical terms, independent of file names, coordinates and project identities.
PHRASES = (
    "phương án", "phá dỡ", "thi công", "thiết kế", "kết cấu", "mặt bằng",
    "mặt đứng", "mặt cắt", "kiến trúc", "nội thất", "xây dựng", "kỹ thuật",
    "vật liệu", "sản phẩm", "sử dụng", "bảo hành", "bảo trì", "bàn giao",
    "điện thoại", "địa chỉ", "tập đoàn", "công ty", "cổ phần", "nhà thầu",
    "khách sạn", "cao cấp", "tư vấn", "công trình", "ngân hàng", "hợp tác",
    "cố định", "nhập khẩu", "độ bền", "độc hại", "lưới inox", "lưới sợi",
    "sợi thủy tinh", "lưới nhựa", "sơn tĩnh điện", "sơn vân gỗ", "trắng sữa",
    "chống thấm", "chống cháy", "cốt thép", "bê tông", "hệ thống", "thông gió",
    "hiện trạng", "định vị", "hồ sơ", "các loại", "cửa lưới", "lưới nhập khẩu",
    "phát triển", "tên công trình", "chủ đầu tư", "vệ sinh", "chi tiết",
    "bản vẽ", "thiết bị", "phòng khách", "diện tích", "kiểm tra",
)
TOKEN = re.compile(r"[^\W\d_]+")


def compatible(raw, target):
    if raw.casefold() == target:
        return True
    if not (raw.islower() or raw.isupper() or raw.istitle()):
        return False
    a, b = plain(raw), plain(target)
    if a == b:
        # Existing Vietnamese marks must agree; allow missing marks.
        def norm(s):
            return unicodedata.normalize("NFD", s.casefold())
        return all(set(norm(x)) <= set(norm(y)) or (x.lower()=="d" and y=="đ")
                   for x,y in zip(raw,target))
    return (len(b) == len(a)+1 and
            any(c in "AEIOUY" and compatible(raw,target[:k]+target[k+1:])
                for k,c in enumerate(b) if b[:k]+b[k+1:] == a))


def complete(text):
    if "://" in text or "@" in text or not any(c.isalpha() and not c.isascii() for c in text):
        return text
    words = list(TOKEN.finditer(text))
    proposals = {}
    for i, first in enumerate(words):
        for phrase in PHRASES:
            parts = phrase.split()
            group = words[i:i+len(parts)]
            if len(group) != len(parts):
                continue
            start,end = first.start(),group[-1].end()
            if (re.search(r"[\d_/.-]$",text[:start]) or re.match(r"[\d_/-]",text[end:])
                    or not all(text[x.end():y.start()] == " " for x,y in zip(group,group[1:]))):
                continue
            if not all(compatible(m.group(),p) for m,p in zip(group,parts)):
                continue
            if not any(m.group().casefold() == p for m,p in zip(group,parts)) and sum(len(m.group()) for m in group)<4:
                continue
            for m,p in zip(group,parts):
                raw = m.group()
                if raw.casefold() != p:
                    value = p.upper() if raw.isupper() and text[start:end].isupper() else p.capitalize() if raw[0].isupper() else p
                    proposals.setdefault(m.span(),set()).add(value)
    for (start,end),values in sorted(proposals.items(),reverse=True):
        if len(values)==1:
            text=text[:start]+next(iter(values))+text[end:]
    return text
