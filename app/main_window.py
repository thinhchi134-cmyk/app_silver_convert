from datetime import datetime, timezone
import json
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QStackedWidget,
    QVBoxLayout, QWidget,
)

from app.pages.image_page import ImagePage
from app.pages.export_page import ExportPage
from app.pages.input_page import InputPage
from app.pages.pdf_scan_page import PdfScanPage
from app.pages.processing_page import ProcessingPage
from app.pages.source_page import SourcePage
from app.theme import STYLE
from core.ai.llm_policy import LLM_ENV, llm_enabled
from app.workers.processing_worker import ProcessingWorker
from core.processing.pause import FILE_PAUSE_REQUEST, PAUSE_REQUEST, PAUSED_EXIT_CODE
from core.processing.job_state import output_folder_name
from core.processing.job_history import checkpoint_path, find_previous_job


ROOT = Path(__file__).resolve().parents[1]

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Silver Extract")
        self.resize(1220, 780)
        self.setMinimumSize(940, 700)
        self.setStyleSheet(STYLE)

        self.output = None
        self.paused_output = None
        self.worker = ProcessingWorker(ROOT, self)
        self.worker.completed.connect(self.finished)
        self.worker.failed_to_start.connect(self.failed_to_start)

        workspace = QWidget()
        workspace.setObjectName("workspace")
        self.setCentralWidget(workspace)
        layout = QHBoxLayout(workspace)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(192)
        navigation = QVBoxLayout(sidebar)
        navigation.setContentsMargins(14, 22, 14, 18)
        navigation.setSpacing(8)
        title = QLabel("Silver Extract")
        title.setObjectName("title")
        subtitle = QLabel("Trích xuất tài liệu và tạo gói upload_ready")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        navigation.addWidget(title)
        navigation.addWidget(subtitle)
        self.preferences = QSettings("ACONS", "Silver Extract")
        self.llm_switch = QCheckBox("Cho phép LLM / VLM")
        self.llm_switch.setChecked(llm_enabled() and
                                   self.preferences.value("allow_llm", False, type=bool))
        self.llm_switch.setToolTip(
            "Áp dụng cho Ollama, AERO, mô tả ảnh, PDF Scan và Agent. "
            "Khi tắt, ảnh trong lô chỉ giữ metadata. OCR thường vẫn hoạt động."
            if llm_enabled() else "Đã khóa bằng SILVER_LLM_ENABLED=0.")
        navigation.addSpacing(16)
        layout.addWidget(sidebar)

        body = QVBoxLayout()
        body.setContentsMargins(22, 20, 22, 20)
        layout.addLayout(body, 1)

        self.source_page = SourcePage(lambda: self.show_page(1))
        self.input_page = InputPage(lambda: self.show_page(0), lambda: self.show_page(2), self.source_page.source_path)
        self.input_page.mode_bar.addWidget(self.llm_switch)
        self.input_page.mode_bar.addStretch()
        self.processing_page = ProcessingPage(
            lambda: self.show_page(1), lambda: self.show_page(3), self.run, self.resume, self.pause,
            lambda: self.pause(after_file=True), self.abort,
        )
        self.retrying_zip = False
        self.export_page = ExportPage(ROOT, lambda: self.show_page(2), self.retry_partial_zip, self.open_saved_export)
        self.worker.output_received.connect(self.processing_page.log.append_output)
        self.worker.progress_received.connect(self.processing_page.progress.receive)
        self.worker.progress_received.connect(self.processing_page.records.receive)
        self.worker.progress_received.connect(self.update_pause_control)
        self.worker.process.started.connect(lambda: self.processing_page.abort_button.setEnabled(True))
        self.worker.abort_failed.connect(self.abort_failed)

        self.image_page = ImagePage(ROOT, self.input_page.python.text)
        self.pdf_scan_page = PdfScanPage(ROOT, self.input_page.python.text)
        self.tabs = []
        self.pages = QStackedWidget()
        for index, (name, page) in enumerate((
            ("Nguồn dữ liệu", self.source_page),
            ("Đầu vào", self.input_page),
            ("Xử lý", self.processing_page),
            ("Xuất kết quả", self.export_page),
            ("Mô tả ảnh", self.image_page),
            ("PDF Scan", self.pdf_scan_page),
        )):
            button = QPushButton(f"{index + 1:02}   {name}")
            button.setObjectName("step")
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, target=index: self.show_page(target))
            navigation.addWidget(button)
            self.tabs.append(button)
            self.pages.addWidget(page)
        navigation.addStretch()
        body.addWidget(self.pages, 1)
        self.worker.process.stateChanged.connect(lambda *_: self.input_page.extraction.setEnabled(not self.worker.running))
        self.llm_switch.toggled.connect(self.change_llm)
        self.llm_switch.setEnabled(llm_enabled())
        self.refresh_llm()
        self.show_page(0)

    def change_llm(self, checked):
        if self.worker.running or self.image_page.running or self.pdf_scan_page.running:
            self.llm_switch.blockSignals(True)
            self.llm_switch.setChecked(not checked)
            self.llm_switch.blockSignals(False)
            QMessageBox.information(self, "Đang xử lý", "Dừng hoặc chờ job kết thúc trước khi đổi LLM.")
            return
        self.preferences.setValue("allow_llm", checked)
        self.refresh_llm()

    def refresh_llm(self):
        allowed = self.llm_switch.isChecked() and llm_enabled()
        for process in (self.worker.process, self.image_page.process, self.pdf_scan_page.process):
            env = process.processEnvironment()
            env.insert(LLM_ENV, "1" if allowed else "0")
            process.setProcessEnvironment(env)
        for index in range(1, len(self.tabs)):
            active = index < 4 or allowed
            self.tabs[index].setEnabled(active)
            self.pages.widget(index).setEnabled(active)
        page = self.input_page
        for box in (page.vlm, page.llm_fix, page.aero, page.pdf_semantic,
                    page.word_adaptive, page.ppt_adaptive, page.text_adaptive,
                    page.structured_adaptive, page.font_fix, page.file_describe,
                    page.semantic_review,
                    *page.agent_roles.values()):
            if not allowed:
                box.setChecked(False)
            box.setEnabled(allowed)
        page.agent_button.setEnabled(allowed)
        page.agent_dialog.setEnabled(allowed)
        if not allowed and self.pages.currentIndex() >= 4:
            self.show_page(1)

    def show_page(self, index):
        if index and not self.tabs[index].isEnabled():
            return
        if index == 1:
            self.input_page.source_display.setText(self.source_page.source_path())
        self.pages.setCurrentIndex(index)
        for number, button in enumerate(self.tabs):
            button.setChecked(number == index)

    def resume(self):
        if self.paused_output is not None:
            self.run(resume_folder=self.paused_output)
            return
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục kết quả của job cũ", self.export_page.destination.text())
        if folder:
            self.run(resume_folder=Path(folder))

    def resume_saved(self, output):
        output = output.resolve()
        try:
            state = json.loads(checkpoint_path(ROOT / "data", output).read_text(encoding="utf-8"))
            if state["settings"].get("no_content", False) == self.input_page.extraction.isChecked():
                raise ValueError("Chọn chế độ trích xuất giống job đã lưu ở bước 02.")
            if state["status"] == "complete":
                raise ValueError("Job này đã hoàn tất.")
            python = Path(state.get("python") or self.input_page.python.text())
            if not python.is_file():
                raise ValueError(f"Không tìm thấy Python đã chọn: {python}")
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.processing_page.finish_job(f"Không mở được job cũ. {error}")
            return
        self.output = output
        self.processing_page.start_job()
        self.export_page.update_result(f"Đang tiếp tục với cấu hình đã lưu tại {output}")
        self.worker.resume(python.resolve(), output)

    def update_pause_control(self, event):
        if event.get("event") == "batch_exported":
            self.export_page.output = Path(event["path"]).parent
            self.export_page.open_button.setEnabled(True)
            self.export_page.status.setText(f"Đã xuất các lô hoàn tất vào {event['path']}")
            return
        if event.get("event") == "job":
            self.processing_page.pause_button.setEnabled(True)
            self.processing_page.file_pause_button.setEnabled(True)
        elif event.get("event") == "export":
            self.processing_page.pause_button.setEnabled(False)
            self.processing_page.file_pause_button.setEnabled(False)

    def pause(self, *, after_file=False):
        if not self.worker.running:
            return
        try:
            (self.output / (FILE_PAUSE_REQUEST if after_file else PAUSE_REQUEST)).touch()
        except OSError as error:
            self.processing_page.log.appendPlainText(f"Không gửi được yêu cầu tạm dừng: {error}")
            return
        self.processing_page.pause_button.setEnabled(False)
        self.processing_page.file_pause_button.setEnabled(False)
        button = self.processing_page.file_pause_button if after_file else self.processing_page.pause_button
        button.setText("Đang chờ lưu tệp…" if after_file else "Đang chờ lưu lô…")

    def abort(self):
        if not self.worker.running:
            return
        answer = QMessageBox.question(
            self, "Dừng job ngay?",
            "Tệp đang xử lý sẽ bị ngắt. Các JSONL đã ghi checkpoint được giữ lại. "
            "Lô đang dở có thể phải chạy lại khi tiếp tục.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.processing_page.abort_button.setEnabled(False)
            if self.worker.abort():
                self.processing_page.progress.update_status("Đang dừng job…", running=True)

    def abort_failed(self, detail):
        self.processing_page.abort_button.setEnabled(True)
        self.processing_page.progress.update_status("Không dừng được job. Xem nhật ký.", running=True)
        self.processing_page.log.appendPlainText(detail)

    def run(self, *, resume_folder=None):
        if self.worker.running:
            return
        if resume_folder is not None:
            self.resume_saved(resume_folder)
            return
        test_limit = self.input_page.test_limit.value() if self.input_page.test_mode.isChecked() else None
        template = "" if test_limit is not None else self.input_page.template.text()
        project = "extractor-test" if test_limit is not None else self.input_page.project.text().strip()
        source = self.source_page.source_path()
        destination = self.export_page.destination.text()
        no_content = not self.input_page.extraction.isChecked()
        export_cad_images = not no_content and self.export_page.export_cad_images.isChecked()
        cad_images_dir = self.export_page.cad_images_destination.text()
        python = self.input_page.python.text()
        oda = self.input_page.oda.text()
        archive_temp_dir = self.input_page.archive_temp_dir.text()
        tesseract = self.input_page.tesseract.text()
        languages = self.input_page.tesseract_languages.text().strip() or "vie+eng"
        if no_content:
            oda = tesseract = archive_temp_dir = ""
        for valid, message in (
            (Path(template).is_file() if template else bool(project) or no_content, "Chọn template JSONL hoặc nhập mã dự án để quét."),
            (source and Path(source).is_dir(), "Chọn thư mục tài liệu gốc."),
            (destination and not Path(destination).is_file(), "Chọn thư mục lưu kết quả."),
            (not export_cad_images or (cad_images_dir and Path(cad_images_dir).is_dir()), "Chọn thư mục lưu ảnh CAD."),
            (python and Path(python).is_file(), "Chọn python.exe của môi trường Silver."),
            (not oda or Path(oda).is_file(), "Kiểm tra đường dẫn đến ODAFileConverter.exe."),
            (not archive_temp_dir or Path(archive_temp_dir).is_dir(), "Chọn thư mục giải nén tạm đã tồn tại."),
            (not tesseract or Path(tesseract).is_file(), "Kiểm tra đường dẫn đến tesseract.exe."),
        ):
            if not valid:
                self.processing_page.finish_job(message)
                return

        raw_path = Path(source).resolve()
        template_path = Path(template).resolve() if template else None
        previous = find_previous_job(ROOT / "data", raw_path, template_path, project, test_limit=test_limit)
        if previous and previous[1].get("settings", {}).get("no_content", False) == no_content:
            folder, state = previous
            dialog = QMessageBox(self)
            dialog.setWindowTitle("Tìm thấy job trước")
            dialog.setText(f"{folder.name} · {len(state['completed_batches']):,} lô đã lưu")
            dialog.setInformativeText("Tiếp tục dùng cấu hình đã lưu. Job mới dùng cấu hình và nơi lưu đang chọn.")
            resume_button = dialog.addButton("Tiếp tục job cũ", QMessageBox.ButtonRole.AcceptRole)
            new_button = dialog.addButton("Tạo job mới", QMessageBox.ButtonRole.ActionRole)
            dialog.addButton(QMessageBox.StandardButton.Cancel)
            dialog.exec()
            if dialog.clickedButton() == resume_button:
                self.resume_saved(folder)
                return
            if dialog.clickedButton() != new_button:
                return

        timestamp = output_folder_name(datetime.now(timezone.utc))
        if test_limit is not None:
            timestamp = timestamp.replace("silver-batches-", "silver-test-", 1)
        self.output = Path(destination).resolve() / timestamp
        self.paused_output = None
        self.processing_page.start_job()
        self.export_page.update_result(f"Đang ghi kết quả vào {self.output}")
        self.worker.start(
            Path(python).resolve(), template_path, raw_path, self.output,
            self.input_page.device.currentData(), Path(oda).resolve() if oda else None,
            tesseract=Path(tesseract).resolve() if tesseract else None, languages=languages,
            project=project, no_content=no_content,
            archive_temp_dir=Path(archive_temp_dir).resolve() if archive_temp_dir else None,
            cad_images_dir=Path(cad_images_dir).resolve() if export_cad_images else None,
            export_ifc_elements=self.export_page.export_ifc_elements.isChecked(),
            cad_unicode_debug=self.export_page.cad_unicode_debug.isChecked(),
            vlm=self.input_page.vlm.isChecked(), vlm_model=self.input_page.vlm_model.text().strip(),
            vlm_limit=self.input_page.vlm_mode.currentData(),
            llm_diacritic=self.input_page.llm_fix.isChecked(),
            llm_model=self.input_page.llm_model.text().strip(),
            aero=self.input_page.aero.isChecked(),
            pdf_semantic=self.input_page.pdf_semantic.isChecked(),
            pdf_adaptive=self.input_page.pdf_adaptive.isChecked(),
            word_adaptive=self.input_page.word_adaptive.isChecked(),
            ppt_adaptive=self.input_page.ppt_adaptive.isChecked(),
            text_adaptive=self.input_page.text_adaptive.isChecked(),
            structured_adaptive=self.input_page.structured_adaptive.isChecked(),
            font_agents=self.input_page.font_fix.isChecked(),
            font_model=self.input_page.font_model.text().strip(),
            file_describe=self.input_page.file_describe.isChecked(),
            describe_model=self.input_page.describe_model.text().strip(),
            semantic_review=self.input_page.semantic_review.isChecked(),
            semantic_model=self.input_page.semantic_model.text().strip(),
            similar_files=self.input_page.similar_files.isChecked(),
            test_limit=test_limit,
            verify_source=self.input_page.verify_source.isChecked(),
            proposed_labels=self.input_page.proposed_labels.isChecked(),
            agents=[name for name, box in self.input_page.agent_roles.items() if box.isChecked()],
            agent_model=self.input_page.agent_model.text().strip(),
            agent_limit=self.input_page.agent_limit.value(),
        )

    def open_saved_export(self):
        if self.worker.running:
            return
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục kết quả của job", self.export_page.destination.text())
        if folder:
            self.export_page.update_result(f"Kết quả đã lưu tại {folder}", Path(folder))

    def retry_partial_zip(self):
        if self.worker.running or self.export_page.output is None:
            return
        output = self.export_page.output.resolve()
        try:
            state = json.loads(checkpoint_path(ROOT / "data", output).read_text(encoding="utf-8"))
            if state["status"] != "complete":
                raise ValueError("Job chưa hoàn tất.")
            python = Path(state.get("python") or self.input_page.python.text()).resolve(strict=True)
            temp = self.input_page.archive_temp_dir.text()
            archive_temp = Path(temp).resolve(strict=True) if temp else None
            if archive_temp and not archive_temp.is_dir():
                raise ValueError("Chọn thư mục giải nén tạm đã tồn tại.")
        except (OSError, ValueError, KeyError) as error:
            self.export_page.status.setText(str(error))
            return
        self.output = output
        self.retrying_zip = True
        self.processing_page.start_job()
        self.export_page.update_result(f"Đang xử lý tiếp ZIP tại {output}")
        self.show_page(2)
        self.worker.retry_zip(python, output, archive_temp)

    def finished(self, code, success):
        if self.retrying_zip:
            self.retrying_zip = False
            message = "Đã cập nhật zip_patch.jsonl và danh sách ZIP PARTIAL." if success else f"Xử lý tiếp ZIP bị gián đoạn (mã {code})."
            self.processing_page.finish_job(message, success=success)
            self.export_page.update_result(message, self.output)
            self.show_page(3)
            return
        self.processing_page.pause_button.setText("Tạm dừng sau lô")
        self.processing_page.file_pause_button.setText("Dừng sau tệp")
        if self.worker.abort_requested and not success and code != PAUSED_EXIT_CODE:
            for request in (PAUSE_REQUEST, FILE_PAUSE_REQUEST):
                try:
                    (self.output / request).unlink(missing_ok=True)
                except OSError as error:
                    self.processing_page.log.appendPlainText(str(error))
            self.paused_output = self.output
            self.processing_page.finish_job("Đã dừng ngay. Các lô đã lưu vẫn có thể tiếp tục.")
            self.export_page.update_result("Job đã dừng. Kết quả chưa hoàn tất.", self.output)
        elif code == PAUSED_EXIT_CODE:
            self.paused_output = self.output
            self.processing_page.finish_job("Đã tạm dừng và lưu checkpoint. Bấm Tiếp tục job để chạy tiếp.")
            self.export_page.update_result("Job đang tạm dừng. Có thể xem báo cáo của các lô đã lưu.", self.output)
        elif success:
            self.paused_output = None
            self.processing_page.finish_job("Đã xử lý xong", success=True)
            ready = self.output / "upload_ready"
            preview = self.output / "output.jsonl"
            if ready.is_dir():
                message = f"Gói upload_ready đã sẵn sàng tại {ready}"
            elif preview.is_file():
                message = f"Kết quả chạy thử: {preview}"
            else:
                message = f"Kết quả tại {self.output}"
            self.export_page.update_result(message, self.output)
            self.show_page(3)
        else:
            self.processing_page.finish_job(f"Xử lý thất bại (mã {code}). Xem nhật ký.")
            self.export_page.update_result("Job gặp lỗi. Xem nhật ký ở trang Xử lý.", self.output)

    def failed_to_start(self, detail):
        self.retrying_zip = False
        self.processing_page.finish_job("Không mở được Python xử lý.")
        self.processing_page.log.appendPlainText(detail)
        self.export_page.update_result("Job chưa khởi động. Xem nhật ký ở trang Xử lý.")

    def closeEvent(self, event):
        if self.image_page.running:
            self.show_page(4)
            self.image_page.status.setText("Dừng xử lý ảnh hoặc chờ hoàn tất trước khi đóng.")
            event.ignore()
            return
        if self.pdf_scan_page.running:
            self.show_page(5)
            self.pdf_scan_page.status.setText("Dừng xử lý PDF hoặc chờ hoàn tất trước khi đóng.")
            event.ignore()
            return
        if self.worker.running:
            self.processing_page.progress.update_status("Có thể đóng cửa sổ sau khi job kết thúc.", running=True)
            event.ignore()
        else:
            super().closeEvent(event)
