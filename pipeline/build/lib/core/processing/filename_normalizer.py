import re


def clean_filename(name):
    # Một số tên tệp trong manifest có hậu tố ghi chú.
    return re.sub(r'\s+\((?:unidentified image|unknown file|unidentified file)\)$', '', name, flags=re.I).strip()
