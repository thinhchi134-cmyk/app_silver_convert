import hashlib

# hash một tệp nguồn bằng thuật toán SHA-256, đọc tệp theo khối 1MB để tránh sử dụng quá nhiều bộ nhớ. Trả về giá trị băm dưới dạng chuỗi hex.
def source_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
