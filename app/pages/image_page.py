import json
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)


class ImagePage(QWidget):
    def __init__(self, root, python):
        super().__init__()
        self.root = root
        self.python = python
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(root))
        env = QProcessEnvironment.systemEnvironment()
        for name, value in {"PYTHONPATH": str(root / "pipeline"), "PYTHONUTF8": "1",
                            "HF_HUB_OFFLINE": "1", "SILVER_IMAGE_PROGRESS": "1"}.items():
            env.insert(name, value)
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self.read_progress)
        self.process.readyReadStandardError.connect(self.read_errors)
        self.process.finished.connect(self.finish)
        self.process.errorOccurred.connect(self.failed)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        title = QLabel("Mô tả ảnh")
        title.setObjectName("section")
        layout.addWidget(title)
        layout.addWidget(QLabel("Chọn một ảnh hoặc cả thư mục. Qwen 4B đọc ảnh trực tiếp, không chạy OCR."))
        panel = QFrame()
        panel.setObjectName("card")
        form = QVBoxLayout(panel)
        form.setContentsMargins(16, 16, 16, 16)
        paths = QHBoxLayout()
        self.source = QLineEdit()
        self.source.setPlaceholderText("Đường dẫn ảnh hoặc thư mục")
        paths.addWidget(self.source, 1)
        self.browse = QPushButton("Chọn ảnh")
        self.folder = QPushButton("Chọn thư mục")
        self.browse.clicked.connect(self.choose_file)
        self.folder.clicked.connect(self.choose_folder)
        paths.addWidget(self.browse)
        paths.addWidget(self.folder)
        form.addLayout(paths)
        self.folder_hint = QLineEdit()
        self.folder_hint.setClearButtonEnabled(True)
        self.folder_hint.setPlaceholderText("Link thư mục gốc (tùy chọn) • Đường dẫn server hoặc URL có tên dự án")
        self.folder_hint.setToolTip("Chỉ đọc thông tin từ đường dẫn. Chọn ảnh hoặc thư mục trên máy ở ô phía trên.")
        form.addWidget(self.folder_hint)
        meta = QHBoxLayout()
        self.metadata = QLineEdit()
        self.metadata.setClearButtonEnabled(True)
        self.metadata.setPlaceholderText("Tùy chọn • JSON/JSONL có ngày tải lên, người tải lên, dự án")
        self.pick_meta = QPushButton("Chọn metadata")
        self.pick_meta.clicked.connect(self.choose_metadata)
        meta.addWidget(self.metadata, 1)
        meta.addWidget(self.pick_meta)
        form.addLayout(meta)
        form.addWidget(QLabel("Tự đọc tên ảnh, thư mục, ngày sửa và EXIF. Bỏ trống thông tin tải lên nếu thiếu nguồn."))
        self.review = QCheckBox("Dùng Qwen 9B kiểm tra các chi tiết chưa chắc chắn")
        self.review.setChecked(True)
        form.addWidget(self.review)
        layout.addWidget(panel)
        actions = QHBoxLayout()
        self.start = QPushButton("Chạy mô tả")
        self.start.setStyleSheet("background:#1556b1;color:white;font-weight:600")
        self.stop = QPushButton("Dừng")
        self.stop.setEnabled(False)
        self.open_file = QPushButton("Mở JSONL")
        self.open_folder = QPushButton("Mở thư mục kết quả")
        self.start.clicked.connect(self.run)
        self.stop.clicked.connect(self.cancel)
        for button in (self.start, self.stop, self.open_file, self.open_folder):
            actions.addWidget(button)
        actions.insertStretch(2)
        for button, folder in ((self.open_file, False), (self.open_folder, True)):
            button.setEnabled(False)
            button.clicked.connect(lambda checked=False, directory=folder: self.open_result(directory))
        layout.addLayout(actions)
        self.status = QLabel("Sẵn sàng. Cần Ollama đang chạy trên máy.")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumBlockCount(1000)
        self.preview.setPlaceholderText("Tên ảnh và mô tả sẽ hiện ở đây sau khi xử lý từng ảnh.")
        layout.addWidget(self.preview, 1)
        self.location = QLineEdit()
        self.location.setReadOnly(True)
        self.location.setPlaceholderText("Mỗi lần chạy tạo một file mới trong data/output/images")
        layout.addWidget(self.location)

    @property
    def running(self):
        return self.process.state() != QProcess.ProcessState.NotRunning

    def choose_metadata(self):
        path, _ = QFileDialog.getOpenFileName(self, "Chọn metadata", "", "Metadata (*.json *.jsonl)")
        if path:
            self.metadata.setText(path)

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh", self.source.text(),
                                              "Ảnh (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)")
        if path:
            self.source.setText(path)

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh", self.source.text())
        if path:
            self.source.setText(path)

    def open_result(self, folder):
        path = self.output.parent if folder else self.output
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.status.setText("Không mở được bằng ứng dụng mặc định. Có thể sao chép đường dẫn bên dưới.")

    def run(self):
        if self.running:
            return
        value = self.source.text().strip().strip('"')
        source = self.root / value
        if not value or not source.exists():
            self.status.setText("Hãy chọn ảnh hoặc thư mục tồn tại.")
            return
        metadata = self.metadata.text().strip().strip('"')
        if metadata and not (self.root / metadata).is_file():
            self.status.setText("Không tìm thấy tệp metadata.")
            return
        python = self.python()
        if not python or not Path(python).is_file():
            self.status.setText("Kiểm tra đường dẫn Python ở mục Đầu vào.")
            return
        self.output = self.root / "data/output/images" / datetime.now().strftime("images-%Y%m%d-%H%M%S-%f.jsonl")
        self.location.setText(str(self.output))
        self.location.setCursorPosition(0)
        self.preview.clear()
        self.cancelled = False
        self.errors = ""
        self.done = self.bad = 0
        self.busy(True)
        self.progress.setRange(0, 0)
        self.status.setText("Đang khởi động bộ đọc ảnh…")
        env = self.process.processEnvironment()
        env.insert("SILVER_IMAGE_FOLDER_HINT", self.folder_hint.text().strip())
        self.process.setProcessEnvironment(env)
        self.process.start(str(python), ["-u", "-m", "silver_transfer", "images", "build",
                                        str(source), str(self.output), "--reviewer",
                                        "qwen3.5:9b" if self.review.isChecked() else "off",
                                        *(["--metadata", metadata] if metadata else [])])

    def busy(self, active):
        for widget in (self.source, self.folder_hint, self.metadata, self.pick_meta, self.browse, self.folder, self.review, self.start):
            widget.setEnabled(not active)
        self.stop.setEnabled(active)
        self.open_file.setEnabled(not active and self.output.is_file())
        self.open_folder.setEnabled(not active and self.output.parent.is_dir())

    def read_progress(self):
        while self.process.canReadLine():
            line = bytes(self.process.readLine()).decode("utf8", "replace")
            if not line.startswith("IMAGE_EVENT "):
                continue
            event = json.loads(line[12:])
            self.progress.setRange(0, event["total"])
            if "result" not in event:
                self.status.setText(f"Đang đọc {self.done + 1}/{event['total']} • {event['path']}")
            else:
                row = event["result"]
                self.done += 1
                self.bad += int("error" in row)
                note = " • Cần xem lại" if event["review"] else ""
                if event.get("unmatched"):
                    note += " • Không khớp metadata"
                self.preview.appendPlainText(row["source_path"] + note + "\n" +
                                             (row.get("description") or row.get("error", "")) + "\n")
            self.progress.setValue(self.done)

    def read_errors(self):
        self.errors = (self.errors + bytes(self.process.readAllStandardError()).decode("utf8", "replace"))[-4000:]

    def cancel(self):
        self.cancelled = True
        self.stop.setEnabled(False)
        self.process.kill()

    def failed(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.busy(False)
            self.progress.setRange(0, 1)
            self.status.setText(self.process.errorString())

    def finish(self, code, state):
        self.read_progress()
        self.read_errors()
        self.busy(False)
        if not self.done:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
        if self.cancelled:
            message = "Đã dừng"
        elif code or state != QProcess.ExitStatus.NormalExit:
            message = "Có lỗi khi xử lý"
            if self.errors and not self.bad:
                self.preview.appendPlainText(self.errors)
        else:
            message = "Hoàn tất"
        self.status.setText(f"{message} • {self.done - self.bad} ảnh thành công • {self.bad} ảnh lỗi")

