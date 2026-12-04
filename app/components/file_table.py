import json
from itertools import islice
from pathlib import Path

from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem


class FileTable(QTableWidget):
    PREVIEW_LIMIT = 50

    def __init__(self):
        super().__init__(0, 2)
        self.setHorizontalHeaderLabels(("Tên tệp", "Đường dẫn gốc"))
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

    def preview(self, template):
        self.setRowCount(0)
        if not template:
            return "Chọn template JSONL để xem trước."
        try:
            with Path(template).open(encoding="utf-8-sig") as stream:
                for line in islice(stream, self.PREVIEW_LIMIT):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("Bản ghi phải là đối tượng JSON.")
                    row = self.rowCount()
                    self.insertRow(row)
                    for column, key in enumerate(("file_name", "file_path")):
                        self.setItem(row, column, QTableWidgetItem(str(record.get(key) or "")))
        except (OSError, ValueError) as error:
            return f"Không đọc được template. {error}"
        return f"Hiển thị {self.rowCount()} bản ghi từ tối đa {self.PREVIEW_LIMIT} dòng đầu."
