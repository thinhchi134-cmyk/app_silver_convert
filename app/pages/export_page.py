import json
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QHeaderView, QTableWidget, QTableWidgetItem

from app.components.file_browser import FileBrowser
from app.pages import Page


class ExportPage(Page):
    def __init__(self, root, go_back):
        super().__init__("Xuất kết quả")
        self.output = None
        self.destination = FileBrowser("Chọn nơi lưu các lần chạy", initial=str(root / "data" / "output"))
        self.form().addRow("Thư mục kết quả", self.destination)
        self.status = QLabel("Kết quả upload_ready sẽ xuất hiện sau khi job hoàn tất.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.content.addWidget(self.status)
        self.review_status = QLabel("Tệp chưa xử lý được sẽ xuất hiện sau khi chạy.")
        self.content.addWidget(self.review_status)
        self.review = QTableWidget(0, 3)
        self.review.setHorizontalHeaderLabels(("Tệp nguồn", "Trạng thái", "Lý do"))
        self.review.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.review.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.content.addWidget(self.review, 1)
        self.open_errors = QPushButton("Mở báo cáo lỗi")
        self.open_errors.setEnabled(False)
        self.open_errors.clicked.connect(self.open_error_report)
        actions = QHBoxLayout()
        back = QPushButton("Về trang xử lý")
        back.clicked.connect(go_back)
        self.open_button = QPushButton("Mở kết quả")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self.open_result)
        actions.addWidget(back)
        actions.addStretch()
        actions.addWidget(self.open_errors)
        actions.addWidget(self.open_button)
        self.content.addLayout(actions)

    def update_result(self, message, directory=None):
        self.output = directory
        self.status.setText(message)
        self.open_button.setEnabled(directory is not None and directory.is_dir())
        self.load_review(directory)

    def load_review(self, directory):
        self.review.setRowCount(0)
        self.error_report = None
        self.open_errors.setEnabled(False)
        self.review_status.setText("Tệp chưa xử lý được sẽ xuất hiện sau khi chạy.")
        if directory is None:
            return
        try:
            location = directory / "job_location.json"
            job = Path(json.loads(location.read_text(encoding="utf-8"))["job_directory"]) if location.is_file() else directory
            report = job / "errors.jsonl"
            if not report.is_file():
                return
            self.error_report = report
            self.open_errors.setEnabled(True)
            total = 0
            with report.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    total += 1
                    if total > 200:
                        continue
                    row = self.review.rowCount()
                    self.review.insertRow(row)
                    for column, key in enumerate(("file_path", "status", "detail")):
                        value = str(record.get(key) or "")
                        item = QTableWidgetItem(value)
                        item.setToolTip(value)
                        self.review.setItem(row, column, item)
            self.review_status.setText(f"Tệp chưa xử lý được · Hiển thị {self.review.rowCount()}/{total}")
        except (OSError, ValueError, KeyError, TypeError):
            self.review_status.setText("Không đọc được báo cáo tệp chưa xử lý.")

    def open_error_report(self):
        if self.error_report:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.error_report)))

    def open_result(self):
        ready = self.output / "upload_ready"
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(ready if ready.is_dir() else self.output)))

