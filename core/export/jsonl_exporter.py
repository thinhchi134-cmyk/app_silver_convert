import json
## đọc các bản ghi JSON từ file JSONL, bỏ qua các dòng trống và báo lỗi nếu có dòng không hợp lệ.

def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)
