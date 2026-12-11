import csv
from itertools import islice
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import mkdtemp
from threading import Thread

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from core.source.extension_inventory import write_inventory


REPORTS = (
    ("Theo đuôi", "thong-ke-duoi-file.csv", ("Đuôi tệp", "Số tệp", "Tỷ lệ (%)")),
    ("Đuôi dạng số", "file-duoi-dang-so.csv", ("Tên tệp", "Đuôi tệp", "Đường dẫn")),
    ("Không có đuôi", "file-khong-co-duoi.csv", ("Tên tệp", "Đuôi tệp", "Đường dẫn")),
    ("Chưa có bộ đọc", "duoi-chua-co-bo-doc.csv", ("Đuôi tệp", "Số tệp", "Tỷ lệ (%)")),
)
PREVIEW_LIMIT = 200


class ExtensionReport(QWidget):
    def __init__(self, source_path):
        super().__init__()
        self.source_path = source_path
        self.results = SimpleQueue()
        self.directory = None
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.show_result)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        self.scan = QPushButton("Thống kê đuôi tệp")
        self.scan.clicked.connect(self.start_scan)
        self.open_csv = QPushButton("Mở CSV của tab")
        self.open_csv.clicked.connect(self.open_selected)
        self.open_folder = QPushButton("Mở thư mục CSV")
        self.open_folder.clicked.connect(self.open_reports)
        for button in (self.open_csv, self.open_folder):
            button.setEnabled(False)
        actions.addWidget(self.scan)
        actions.addStretch()
        actions.addWidget(self.open_csv)
        actions.addWidget(self.open_folder)
        layout.addLayout(actions)
        self.status = QLabel("Chọn nguồn để đếm theo đuôi tệp và xuất CSV.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.tabs = QTabWidget()
        self.tables = []
        for title, _, headings in REPORTS:
            table = QTableWidget(0, len(headings))
            table.setHorizontalHeaderLabels(headings)
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.horizontalHeader().setSectionResizeMode(len(headings) - 1, QHeaderView.ResizeMode.Stretch)
            self.tabs.addTab(table, title)
            self.tables.append(table)
        self.tabs.hide()
        layout.addWidget(self.tabs, 1)

    def start_scan(self):
        source = self.source_path()
        if not source:
            self.status.setText("Hãy chọn thư mục nguồn trước.")
            return
        destination = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu CSV")
        if not destination:
            return
        self.scan.setEnabled(False)
        self.open_csv.setEnabled(False)
        self.open_folder.setEnabled(False)
        self.tabs.hide()
        self.directory = None
        self.status.setText(f"Đang quét {source}…")
        Thread(target=self.scan_source, args=(source, destination), daemon=True).start()
        self.timer.start()

    def scan_source(self, source, destination):
        try:
            root = Path(source).resolve(strict=True)
            target = Path(destination).resolve(strict=True)
            if target.is_relative_to(root):
                raise ValueError("Chọn thư mục lưu CSV bên ngoài nguồn đang quét.")
            directory = Path(mkdtemp(prefix="thong-ke-duoi-", dir=target))
            paths = [directory / report[1] for report in REPORTS]
            summary, numeric, missing, unsupported = paths
            counts, errors = write_inventory(
                root, summary, numeric_output=numeric, no_extension_output=missing,
                unsupported_output=unsupported,
            )
            previews = []
            for path in paths:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    rows = csv.reader(stream)
                    next(rows)
                    previews.append(list(islice(rows, PREVIEW_LIMIT)))
        except (OSError, ValueError, ImportError, csv.Error) as error:
            self.results.put((None, f"Không xuất được CSV. {error}"))
        else:
            self.results.put(((directory, counts, errors, previews), str(root)))

    def show_result(self):
        try:
            data, message = self.results.get_nowait()
        except Empty:
            return
        self.timer.stop()
        self.scan.setEnabled(True)
        self.status.setToolTip("")
        if data is None:
            self.status.setText(message)
            return
        self.directory, counts, errors, previews = data
        for table, rows in zip(self.tables, previews):
            table.setRowCount(len(rows))
            for index, row in enumerate(rows):
                for column, value in enumerate(row):
                    item = QTableWidgetItem(value)
                    item.setToolTip(value)
                    table.setItem(index, column, item)
        self.tabs.show()
        self.open_csv.setEnabled(True)
        self.open_folder.setEnabled(True)
        note = f" · Quét chưa đủ ({len(errors):,} lỗi truy cập)" if errors else ""
        self.status.setText(
            f"{sum(counts.values()):,} tệp · {len(counts) - int('' in counts):,} loại đuôi · "
            f"{counts['']:,} không đuôi{note}. Xem tối đa {PREVIEW_LIMIT} dòng mỗi tab. "
            f"Đã lưu {len(REPORTS)} CSV tại {self.directory}"
        )
        self.status.setToolTip("\n".join([message, *(str(error) for error in errors[:10])]))

    def open_selected(self):
        if self.directory:
            name = REPORTS[self.tabs.currentIndex()][1]
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.directory / name)))

    def open_reports(self):
        if self.directory:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.directory)))
