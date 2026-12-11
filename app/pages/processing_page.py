from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget

from app.components.log_panel import LogPanel
from app.components.progress_panel import ProgressPanel
from app.components.record_tables import RecordTables
from app.pages import Page


class ProcessingPage(Page):
    def __init__(self, go_back, go_export, run, resume, pause, pause_after_file, abort):
        super().__init__("Xử lý")
        self.progress = ProgressPanel()
        self.log = LogPanel()
        self.records = RecordTables()
        self.content.addWidget(self.progress)
        split = QSplitter(Qt.Orientation.Horizontal)
        log_panel = QWidget()
        log_layout = QVBoxLayout(log_panel)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.addWidget(QLabel("Nhật ký xử lý"))
        log_layout.addWidget(self.log, 1)
        split.addWidget(log_panel)
        split.addWidget(self.records)
        split.setSizes([350, 550])
        self.content.addWidget(split, 1)
        actions = QHBoxLayout()
        back = QPushButton("Quay lại")
        back.clicked.connect(go_back)
        export = QPushButton("Cấu hình đầu ra")
        export.clicked.connect(go_export)
        self.run_button = QPushButton("Chạy xử lý")
        self.run_button.setObjectName("run")
        self.run_button.clicked.connect(run)
        self.resume_button = QPushButton("Tiếp tục job")
        self.resume_button.clicked.connect(resume)
        self.pause_button = QPushButton("Tạm dừng sau lô")
        self.pause_button.setEnabled(False)
        self.pause_button.clicked.connect(pause)
        self.file_pause_button = QPushButton("Dừng sau tệp")
        self.file_pause_button.setEnabled(False)
        self.file_pause_button.clicked.connect(pause_after_file)
        self.abort_button = QPushButton("Dừng ngay")
        self.abort_button.setObjectName("abort")
        self.abort_button.setEnabled(False)
        self.abort_button.clicked.connect(abort)
        actions.addStretch()
        actions.addWidget(self.pause_button)
        actions.addWidget(self.file_pause_button)
        actions.addWidget(self.abort_button)
        self.content.addLayout(actions)
        actions = QHBoxLayout()
        actions.addWidget(back)
        actions.addWidget(export)
        actions.addStretch()
        actions.addWidget(self.resume_button)
        actions.addWidget(self.run_button)
        self.content.addLayout(actions)

    def start_job(self):
        self.log.clear()
        self.records.reset()
        self.progress.start()
        self.run_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.file_pause_button.setEnabled(False)
        self.abort_button.setEnabled(False)

    def finish_job(self, message, *, success=False):
        self.progress.update_status(message, success=success)
        self.run_button.setEnabled(True)
        self.resume_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.file_pause_button.setEnabled(False)
        self.abort_button.setEnabled(False)
