from html import escape
import sys

from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QLineEdit, QPushButton

from app.components.file_browser import FileBrowser
from app.components.file_table import FileTable
from app.pages import Page
from core.processing.job_state import DEFAULT_JOB_TEMP_DIR


class InputPage(Page):
    def __init__(self, go_back, go_next):
        super().__init__("Đầu vào")
        self.template = FileBrowser("Chọn template", file_filter="JSONL (*.jsonl)")
        self.project = QLineEdit()
        self.project.setPlaceholderText("Ví dụ p132xx. Dùng khi không chọn template.")
        self.python = FileBrowser("Chọn Python xử lý", file_filter="Python (python.exe);;Mọi tệp (*)", initial=sys.executable)
        self.oda = FileBrowser("Tự tìm nếu bỏ trống", file_filter="Ứng dụng (*.exe)")
        self.archive_temp_dir = FileBrowser("Để trống để dùng thư mục tạm mặc định")
        self.archive_temp_dir.setToolTip("Các file giải nén được dọn sau khi xử lý archive.")
        self.tesseract = FileBrowser("Tự tìm nếu bỏ trống · dùng cho PDF scan", file_filter="Ứng dụng (*.exe)")
        self.tesseract_languages = QLineEdit("vie+eng")
        self.vlm = QCheckBox("Đánh giá OCR và mô tả ảnh bằng Ollama")
        self.vlm_mode = QComboBox()
        self.vlm_mode.addItem("Thử tối đa 30 lượt", 30)
        self.vlm_mode.addItem("Tất cả ảnh đủ điều kiện", 0)
        self.vlm_mode.setEnabled(False)
        self.vlm.toggled.connect(self.vlm_mode.setEnabled)
        self.vlm_model = QLineEdit()
        self.vlm_model.setPlaceholderText("Mặc định qwen3.5:4b · hoặc nhập tên model local")
        self.vlm_model.setEnabled(False)
        self.vlm.toggled.connect(self.vlm_model.setEnabled)
        self.device = QComboBox()
        self.device.addItem("CPU", "cpu")
        self.device.addItem("GPU NVIDIA", "gpu")
        form = self.form()
        form.addRow("Template Silver", self.template)
        form.addRow("Mã dự án khi quét", self.project)
        form.addRow("Python xử lý", self.python)
        form.addRow("ODA Converter", self.oda)
        form.addRow("Thư mục giải nén tạm", self.archive_temp_dir)
        default_url = escape(QUrl.fromLocalFile(str(DEFAULT_JOB_TEMP_DIR)).toString())
        default_path = escape(str(DEFAULT_JOB_TEMP_DIR))
        default_hint = QLabel(f'Để trống sẽ dùng thư mục tạm dưới <a href="{default_url}">{default_path}</a>.')
        default_hint.setWordWrap(True)
        default_hint.setOpenExternalLinks(True)
        form.addRow("", default_hint)
        form.addRow("Thiết bị OCR", self.device)
        form.addRow("Tesseract (tùy chọn)", self.tesseract)
        form.addRow("Ngôn ngữ Tesseract", self.tesseract_languages)
        form.addRow("AI mô tả ảnh", self.vlm)
        form.addRow("Model Ollama", self.vlm_model)
        form.addRow("Phạm vi AI", self.vlm_mode)

        self.preview_status = QLabel()
        self.preview_status.setWordWrap(True)
        self.table = FileTable()
        self.template.field.textChanged.connect(self.clear_preview)
        preview_button = QPushButton("Xem trước template")
        preview_button.clicked.connect(self.preview)
        self.content.addWidget(preview_button)
        self.content.addWidget(self.preview_status)
        self.content.addWidget(self.table, 1)
        self.actions(left=(("Quay lại", go_back),), right=(("Tiếp tục", go_next),))

    def clear_preview(self):
        self.table.setRowCount(0)
        self.preview_status.clear()

    def preview(self):
        self.preview_status.setText(self.table.preview(self.template.text()))
