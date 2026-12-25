"""Trang 06 — PDF Scan: PDF Semantic Extraction bằng VLM cục bộ.

Chạy `python -m silver_transfer pdf-semantic` như một QProcess riêng
(pattern giống trang Mô tả ảnh), theo dõi tiến độ theo tài liệu và theo
từng trang qua các sự kiện PDF_EVENT, hỗ trợ tạm dừng (pause file),
tiếp tục (resume qua checkpoint theo SHA file) và chạy lại trang lỗi.
"""
import json
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

PAUSE_REQUEST = "data/temp/pdf-scan-pause.request"


STAGE_LABELS = {
    "classification": "Phân loại trang",
    "overview": "Tổng quan tài liệu",
    "extraction": "Trích xuất trang scan",
    "verification": "Kiểm chứng trường critical",
    "table_merge": "Ghép bảng xuyên trang",
    "reference_resolution": "Giải quyết tham chiếu chéo",
    "section_synthesis": "Tổng hợp section",
    "document_synthesis": "Tổng hợp tài liệu",
    "jsonl_export": "Xuất JSONL",
}


class PdfScanPage(QWidget):
    def __init__(self, root, python):
        super().__init__()
        self.root = root
        self.python = python
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(root))
        env = QProcessEnvironment.systemEnvironment()
        for name, value in {"PYTHONPATH": str(root / "pipeline"), "PYTHONUTF8": "1",
                            "HF_HUB_OFFLINE": "1", "SILVER_PDF_PROGRESS": "1"}.items():
            env.insert(name, value)
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self.read_progress)
        self.process.readyReadStandardError.connect(self.read_errors)
        self.process.finished.connect(self.finish)
        self.process.errorOccurred.connect(self.failed)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        title = QLabel("PDF Scan — trích xuất ngữ nghĩa bằng Vision Language Model")
        title.setObjectName("section")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            "Chọn một PDF hoặc thư mục chứa PDF. Trang scan được đọc bởi Qwen local "
            "(Ollama) kèm document memory; trang có text gốc giữ nguyên bộ đọc cũ. "
            "Không OCR trang scan hai lần."))

        panel = QFrame()
        panel.setObjectName("card")
        form = QVBoxLayout(panel)
        form.setContentsMargins(16, 16, 16, 16)
        paths = QHBoxLayout()
        self.source = QLineEdit()
        self.source.setPlaceholderText("Đường dẫn PDF hoặc thư mục chứa PDF")
        paths.addWidget(self.source, 1)
        self.browse = QPushButton("Chọn PDF")
        self.folder = QPushButton("Chọn thư mục")
        self.browse.clicked.connect(self.choose_file)
        self.folder.clicked.connect(self.choose_folder)
        paths.addWidget(self.browse)
        paths.addWidget(self.folder)
        form.addLayout(paths)

        options = QHBoxLayout()
        options.addWidget(QLabel("Model đọc:"))
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(["qwen3.5:4b", "qwen3.5:9b"])
        options.addWidget(self.model, 1)
        options.addWidget(QLabel("Model kiểm tra:"))
        self.verifier = QComboBox()
        self.verifier.setEditable(True)
        self.verifier.addItems(["qwen3.5:9b", "qwen3.5:4b"])
        options.addWidget(self.verifier, 1)
        form.addLayout(options)

        options2 = QHBoxLayout()
        options2.addWidget(QLabel("Chế độ xử lý:"))
        self.mode = QComboBox()
        self.mode.addItems(["FAST", "BALANCED", "HIGH_ACCURACY"])
        self.mode.setCurrentText("BALANCED")
        self.mode.setToolTip("FAST: nhanh, ít gọi model. BALANCED: mặc định. "
                             "HIGH_ACCURACY: độ phân giải cao, crop chi tiết, "
                             "verification trường critical.")
        options2.addWidget(self.mode)
        options2.addWidget(QLabel("Số PDF mỗi lần chạy (0 = tất cả):"))
        self.limit = QSpinBox()
        self.limit.setRange(0, 100000)
        self.limit.setSpecialValueText("Tất cả")
        options2.addWidget(self.limit)
        form.addLayout(options2)

        toggles = QHBoxLayout()
        self.review = QCheckBox("Verification trường critical bằng model kiểm tra")
        self.review.setChecked(True)
        self.embeddings = QCheckBox("Embedding hỗ trợ nội bộ (SigLIP2 + E5)")
        self.embeddings.setToolTip("Chỉ dùng để nhóm bố cục và truy xuất ngữ cảnh nội bộ; "
                                   "vector không vào JSONL kết quả.")
        toggles.addWidget(self.review)
        toggles.addWidget(self.embeddings)
        toggles.addStretch()
        form.addLayout(toggles)
        layout.addWidget(panel)

        actions = QHBoxLayout()
        self.start = QPushButton("Chạy trích xuất")
        self.start.setStyleSheet("background:#1556b1;color:white;font-weight:600")
        self.pause = QPushButton("Tạm dừng")
        self.pause.setEnabled(False)
        self.resume = QPushButton("Tiếp tục")
        self.resume.setEnabled(False)
        self.retry = QPushButton("Chạy lại trang lỗi")
        self.retry.setEnabled(False)
        self.stop = QPushButton("Dừng")
        self.stop.setEnabled(False)
        self.open_file = QPushButton("Mở JSONL")
        self.open_file.setEnabled(False)
        self.open_folder = QPushButton("Mở thư mục kết quả")
        self.open_folder.setEnabled(False)
        self.start.clicked.connect(self.run)
        self.pause.clicked.connect(self.request_pause)
        self.resume.clicked.connect(self.run_resume)
        self.retry.clicked.connect(self.run_retry)
        self.stop.clicked.connect(self.cancel)
        self.open_file.clicked.connect(lambda: self.open_result(False))
        self.open_folder.clicked.connect(lambda: self.open_result(True))
        for button in (self.start, self.pause, self.resume, self.retry, self.stop,
                       self.open_file, self.open_folder):
            actions.addWidget(button)
        actions.insertStretch(7)
        layout.addLayout(actions)

        self.status = QLabel("Sẵn sàng. Cần Ollama đang chạy trên máy (127.0.0.1:11434).")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        counters = QHBoxLayout()
        self.doc_progress = QProgressBar()
        self.doc_progress.setFormat("Tệp %v/%m")
        self.page_progress = QProgressBar()
        self.page_progress.setFormat("Trang %v/%m")
        self.counts = QLabel("0 tài liệu · 0 trang OK · 0 trang lỗi · 0 cần review")
        counters.addWidget(self.doc_progress, 2)
        counters.addWidget(self.page_progress, 2)
        counters.addWidget(self.counts, 3)
        layout.addLayout(counters)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumBlockCount(500)
        self.preview.setPlaceholderText(
            "Category, description và số chunk của từng tài liệu sẽ hiện ở đây.")
        layout.addWidget(self.preview, 1)
        self.location = QLineEdit()
        self.location.setReadOnly(True)
        self.location.setPlaceholderText(
            "Mỗi lần chạy tạo một file mới trong data/output/pdf-semantic")
        layout.addWidget(self.location)

        self.output = None
        self.last_args = None
        self.done_docs = self.bad_docs = self.ok_pages = self.bad_pages = 0
        self.review_pages = 0
        self.cancelled = False
        self.errors = ""
        self.paused = False

    # -- widgets -------------------------------------------------------------
    @property
    def running(self):
        return self.process.state() != QProcess.ProcessState.NotRunning

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Chọn PDF", self.source.text(),
                                              "PDF (*.pdf)")
        if path:
            self.source.setText(path)

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Chọn thư mục PDF", self.source.text())
        if path:
            self.source.setText(path)

    def open_result(self, folder):
        if self.output is None:
            return
        path = self.output.parent if folder else self.output
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.status.setText("Không mở được bằng ứng dụng mặc định. "
                                "Sao chép đường dẫn bên dưới.")

    def request_pause(self):
        pause_path = self.root / PAUSE_REQUEST
        try:
            pause_path.parent.mkdir(parents=True, exist_ok=True)
            pause_path.touch()
            self.pause.setEnabled(False)
            self.status.setText("Đã gửi yêu cầu tạm dừng; hoàn tất trang hiện tại rồi lưu checkpoint…")
        except OSError as error:
            self.status.setText(f"Không gửi được yêu cầu tạm dừng: {error}")

    # -- run ------------------------------------------------------------------
    def _build_command(self, retry=False):
        args = ["-u", "-m", "silver_transfer", "pdf-semantic",
                self.source.text().strip().strip('"'), str(self.output),
                "--mode", self.mode.currentText(),
                "--model", self.model.currentText().strip(),
                "--verifier", self.verifier.currentText().strip(),
                "--pause-file", str(self.root / PAUSE_REQUEST)]
        if not self.review.isChecked():
            args.append("--no-verify")
        if self.embeddings.isChecked():
            args.append("--embeddings")
        if retry:
            args.append("--retry-failed")
        elif self.limit.value():
            args.extend(["--limit", str(self.limit.value())])
        return args

    def run(self, resume=False, retry=False):
        if self.running:
            return
        value = self.source.text().strip().strip('"')
        source = self.root / value if not Path(value).is_absolute() else Path(value)
        if not value or not source.exists():
            self.status.setText("Hãy chọn PDF hoặc thư mục tồn tại.")
            return
        python = self.python()
        if not python or not Path(python).is_file():
            self.status.setText("Kiểm tra đường dẫn Python ở mục Đầu vào.")
            return
        # Mỗi lần chạy (kể cả tiếp tục/chạy lại) tạo một JSONL mới; phần tiếp
        # tục dựa vào checkpoint theo SHA file trong data/cache/pdf-semantic.
        (self.root / PAUSE_REQUEST).unlink(missing_ok=True)
        suffix = "-retry" if retry else "-resume" if resume else ""
        self.output = self.root / "data/output/pdf-semantic" / datetime.now().strftime(
            f"pdfscan-%Y%m%d-%H%M%S{suffix}.jsonl")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.location.setText(str(self.output))
        self.location.setCursorPosition(0)
        if not resume and not retry:
            self.preview.clear()
            self.done_docs = self.bad_docs = self.ok_pages = self.bad_pages = 0
            self.review_pages = 0
            self.doc_progress.setValue(0)
            self.page_progress.setValue(0)
        self.last_args = [str(python)] + self._build_command(retry=retry)
        self.cancelled = False
        self.paused = False
        self.errors = ""
        self.busy(True)
        self.doc_progress.setRange(0, 0)
        self.page_progress.setRange(0, 0)
        self.status.setText(("Đang tiếp tục…" if resume else
                             "Đang chạy lại trang lỗi…" if retry else
                             "Đang khởi động bộ trích xuất PDF…"))
        env = self.process.processEnvironment()
        env.insert("SILVER_PDF_FOLDER_HINT", "")
        self.process.setProcessEnvironment(env)
        self.process.start(self.last_args[0], self.last_args[1:])

    def run_resume(self):
        self.run(resume=True)

    def run_retry(self):
        self.run(retry=True)

    def busy(self, active):
        for widget in (self.source, self.browse, self.folder, self.model, self.verifier,
                       self.mode, self.limit, self.review, self.embeddings, self.start):
            widget.setEnabled(not active)
        self.pause.setEnabled(active)
        self.stop.setEnabled(active)
        self.resume.setEnabled(not active and self.output is not None
                               and self.output.parent.is_dir())
        self.retry.setEnabled(not active and self.output is not None)
        self.open_file.setEnabled(not active and self.output.is_file())
        self.open_folder.setEnabled(not active and self.output.parent.is_dir())

    # -- progress ---------------------------------------------------------------
    def read_progress(self):
        while self.process.canReadLine():
            line = bytes(self.process.readLine()).decode("utf8", "replace")
            if not line.startswith("PDF_EVENT "):
                continue
            try:
                event = json.loads(line[10:])
            except ValueError:
                continue
            kind = event.get("event")
            if kind == "overview":
                self.doc_progress.setRange(0, 1)
                self.preview.appendPlainText(
                    f"[{event.get('file')}] Category: {event.get('category')} · "
                    f"{event.get('pages')} trang · secondary: "
                    f"{', '.join(event.get('secondary') or []) or '—'}")
            elif kind == "page":
                state = event.get("state")
                if state == "FAILED":
                    self.bad_pages += 1
                elif state in ("EXTRACTED", "VERIFIED", "REQUIRES_REVIEW", "PARTIAL"):
                    self.ok_pages += 1
                    if state == "REQUIRES_REVIEW":
                        self.review_pages += 1
                done = event.get("done")
                total = event.get("total")
                if done and total:
                    self.page_progress.setRange(0, total)
                    self.page_progress.setValue(done)
                self.status.setText(
                    f"Trang {event.get('page')}/{event.get('total')} · {state} · "
                    f"{event.get('file')}")
            elif kind == "stage":
                label = STAGE_LABELS.get(event.get("stage"),
                                         event.get("stage") or "Đang xử lý")
                suffix = ""
                if event.get("file"):
                    suffix += f" · {event['file']}"
                if event.get("page"):
                    suffix += f" · trang {event['page']}"
                self.status.setText(label + suffix)
            elif kind == "document":
                self.done_docs += 1
                if event.get("status") not in ("SUCCESS", "PARTIAL", "PAUSED",
                                               "REQUIRES_REVIEW"):
                    self.bad_docs += 1
                if event.get("requires_review"):
                    self.review_pages += 0  # tài liệu cần review đã đếm theo trang
                self.preview.appendPlainText(
                    f"[{event.get('file')}] {event.get('status')} · "
                    f"{event.get('chunks')} chunk · cần review: "
                    f"{'có' if event.get('requires_review') else 'không'} · "
                    f"{event.get('seconds')}s")
                self.doc_progress.setRange(0, max(self.done_docs + self.bad_docs, 1))
            elif kind == "paused":
                self.paused = True
            elif kind == "file_start":
                pass
            self.counts.setText(
                f"{self.done_docs} tài liệu · {self.ok_pages} trang OK · "
                f"{self.bad_pages} trang lỗi · {self.review_pages} cần review")

    def read_errors(self):
        self.errors = (self.errors + bytes(self.process.readAllStandardError())
                       .decode("utf8", "replace"))[-4000:]

    def cancel(self):
        self.cancelled = True
        self.stop.setEnabled(False)
        self.process.kill()

    def failed(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.busy(False)
            self.doc_progress.setRange(0, 1)
            self.status.setText(self.process.errorString())

    def finish(self, code, state):
        self.read_progress()
        self.read_errors()
        self.busy(False)
        if self.cancelled:
            message = "Đã dừng. Checkpoint các trang đã xong được giữ lại."
        elif self.paused or code == 77:
            message = ("Đã tạm dừng và lưu checkpoint. Bấm Tiếp tục để chạy tiếp "
                       "(các trang đã xong sẽ được bỏ qua).")
        elif code or state != QProcess.ExitStatus.NormalExit:
            message = "Có lỗi khi xử lý."
            if self.errors and not self.bad_docs:
                self.preview.appendPlainText(self.errors)
        else:
            message = "Hoàn tất."
        self.status.setText(
            f"{message} {self.done_docs} tài liệu xong · {self.bad_docs} lỗi · "
            f"{self.ok_pages} trang OK · {self.bad_pages} trang lỗi · "
            f"{self.review_pages} cần review")
        if self.errors and (self.bad_docs or self.bad_pages) and message == "Hoàn tất.":
            self.preview.appendPlainText(self.errors)
