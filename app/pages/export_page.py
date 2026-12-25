import json
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QHeaderView, QTabWidget, QTableWidget, QTableWidgetItem

from app.components.file_browser import FileBrowser
from app.pages import Page


class ExportPage(Page):
    def __init__(self, root, go_back, retry_zip, open_job):
        super().__init__("Xuất kết quả")
        self.output = None
        self.destination = FileBrowser("Chọn nơi lưu các lần chạy", initial=str(root / "data" / "output"))
        form = self.form()
        form.addRow("Thư mục kết quả", self.destination)
        self.export_cad_images = QCheckBox("Xuất ảnh CAD và ảnh proxy riêng nếu có")
        self.export_cad_images.setToolTip(
            "Tạo ảnh xem toàn bản vẽ và thêm ảnh .proxy-only.png khi DXF có proxy graphics đã lưu."
        )
        self.cad_images_destination = FileBrowser("Chọn nơi lưu ảnh CAD")
        self.cad_images_destination.setEnabled(False)
        self.export_cad_images.toggled.connect(self.cad_images_destination.setEnabled)
        form.addRow(self.export_cad_images)
        self.cad_images_status = QLabel(
            "Ảnh proxy chỉ có thể xuất khi bản vẽ chứa proxy graphics đã lưu; không thay đổi DWG gốc."
        )
        self.cad_images_status.setWordWrap(True)
        form.addRow(self.cad_images_status)
        self.cad_unicode_debug = QCheckBox("Chuy\u1ec3n text CAD sang Unicode; l\u01b0u DXF n\u1ebfu an to\u00e0n v\u00e0 c\u00e1c file debug")
        self.cad_unicode_debug.setToolTip("B\u1ea3n v\u1ebd g\u1ed1c lu\u00f4n \u0111\u01b0\u1ee3c gi\u1eef. N\u1ebfu c\u00f3 proxy, app kh\u00f4ng ghi l\u1ea1i DXF; ch\u1ec9 l\u01b0u sidecar v\u00e0 tr\u00edch text t\u1eeb ngu\u1ed3n.")
        form.addRow(self.cad_unicode_debug)
        form.addRow("Thư mục ảnh CAD", self.cad_images_destination)
        self.export_ifc_elements = QCheckBox("Xuất tọa độ cấu kiện IFC")
        form.addRow(self.export_ifc_elements)
        self.status = QLabel("Thư mục upload_ready được cập nhật sau mỗi lô hoàn tất.")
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
        tabs = QTabWidget()
        tabs.addTab(self.review, "Lỗi xử lý")
        self.zip_review = QTableWidget(0, 5)
        self.zip_review.setHorizontalHeaderLabels(("ZIP nguồn", "Đã thử / đã thấy", "Hoàn tất", "Có trong JSONL", "Lý do"))
        self.zip_review.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.zip_review.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        tabs.addTab(self.zip_review, "ZIP PARTIAL")
        self.content.addWidget(tabs, 1)
        self.open_errors = QPushButton("Mở báo cáo lỗi")
        self.open_errors.setEnabled(False)
        self.open_errors.clicked.connect(self.open_error_report)
        actions = QHBoxLayout()
        back = QPushButton("Về trang xử lý")
        back.clicked.connect(go_back)
        self.open_button = QPushButton("Mở kết quả")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self.open_result)
        self.open_combined = QPushButton("Mở file tổng")
        self.open_combined.setEnabled(False)
        self.open_combined.clicked.connect(self.open_combined_file)
        self.open_cad_images = QPushButton("Mở ảnh CAD / proxy")
        self.open_cad_images.setEnabled(False)
        self.open_cad_images.clicked.connect(self.open_cad_images_folder)
        self.retry_zip = QPushButton("Xử lý tiếp ZIP")
        self.retry_zip.setEnabled(False)
        self.retry_zip.clicked.connect(retry_zip)
        select_job = QPushButton("Chọn job đã lưu…")
        select_job.clicked.connect(open_job)
        actions.addWidget(back)
        actions.addStretch()
        actions.addWidget(self.open_errors)
        actions.addWidget(self.open_cad_images)
        actions.addWidget(self.open_button)
        actions.addWidget(self.open_combined)
        actions.addWidget(select_job)
        actions.addWidget(self.retry_zip)
        self.content.addLayout(actions)

    def update_result(self, message, directory=None):
        self.output = directory
        self.status.setText(message)
        self.open_button.setEnabled(directory is not None and directory.is_dir())
        self.open_combined.setEnabled(directory is not None and (directory / "tong-hop.jsonl").is_file())
        self.load_cad_images_location(directory)
        self.load_review(directory)
        self.load_zip_review(directory)

    def load_cad_images_location(self, directory):
        self.cad_images_path = None
        self.open_cad_images.setEnabled(False)
        location_file = directory / "cad_images_location.json" if directory else None
        if not location_file or not location_file.is_file():
            self.cad_images_status.setText(
                "Ảnh CAD/proxy chưa được bật cho job này hoặc chưa có thư mục ảnh."
            )
            return
        try:
            location = json.loads(location_file.read_text(encoding="utf-8"))
            path = Path(location["path"])
            if path.is_dir():
                self.cad_images_path = path
                self.open_cad_images.setEnabled(True)
                self.cad_images_status.setText(
                    f"Ảnh CAD và proxy (nếu có) được lưu tại: {path}"
                )
        except (OSError, ValueError, KeyError, TypeError):
            self.cad_images_status.setText("Không đọc được đường dẫn thư mục ảnh CAD/proxy.")

    def open_cad_images_folder(self):
        if self.cad_images_path and self.cad_images_path.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.cad_images_path)))

    def load_zip_review(self, directory):
        self.zip_review.setRowCount(0)
        self.retry_zip.setEnabled(False)
        report = directory / "zip_partial.jsonl" if directory else None
        if not report or not report.is_file():
            return
        try:
            with report.open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    row = self.zip_review.rowCount()
                    self.zip_review.insertRow(row)
                    attempted = record["files_processed"]
                    seen = record["files_discovered"]
                    for column, value in enumerate((
                        record["file_path"], f"{attempted}/{seen}" if seen is not None else None,
                        record["files_completed"], record["files_in_jsonl"], record["detail"],
                    )):
                        text = str(value) if value is not None else "—"
                        item = QTableWidgetItem(text)
                        item.setToolTip(text)
                        self.zip_review.setItem(row, column, item)
                    if seen is not None:
                        self.retry_zip.setEnabled(True)
        except (OSError, ValueError, KeyError):
            self.retry_zip.setEnabled(False)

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

    def open_combined_file(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output / "tong-hop.jsonl")))

    def open_result(self):
        ready = self.output / "upload_ready"
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(ready if ready.is_dir() else self.output)))

