from ftfy import fix_encoding

samples = [
    "Tiáº¿ng Viá»‡t",
    "CÃ´ng ty",
    "MÃ ĐƠN HÀNG",
    "XÂY DỰNG",
]

for text in samples:
    print(text, "->", fix_encoding(text))