from html import escape
import os
from pathlib import Path
import sys

from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import (
    QHBoxLayout, QCheckBox, QComboBox, QDialog, QFormLayout, QFrame, QHeaderView, QLabel,
    QLayout, QLineEdit, QPushButton, QScrollArea, QSpinBox, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from app.components.extension_report import ExtensionReport
from app.components.file_browser import FileBrowser
from app.components.file_table import FileTable
from app.pages import Page
from core.processing.job_state import DEFAULT_JOB_TEMP_DIR
from core.source.template_inventory import summarize_template


class InputPage(Page):
    def __init__(self, go_back, go_next, source_path):
        super().__init__("Đầu vào")
        self.source_path = source_path
        self.source_display = QLineEdit(readOnly=True)
        self.source_display.setPlaceholderText("Chọn nguồn ở bước 01")
        self.content.addWidget(self.source_display)
        self.extraction = QCheckBox("Bật trích xuất nội dung")
        self.mode_bar = QHBoxLayout()
        self.mode_bar.addWidget(self.extraction)
        self.content.addLayout(self.mode_bar)
        self.extraction.setText("Trích xuất nội dung tệp")
        self.extraction.setToolTip("Bỏ chọn để giữ template PENDING, chunks rỗng và detail trống. Các bước quản lý lô vẫn hoạt động.")
        self.extension_dialog = QDialog(self)
        self.extension_dialog.setWindowTitle("Thống kê đuôi tệp nguồn")
        self.extension_dialog.resize(740, 480)
        QVBoxLayout(self.extension_dialog).addWidget(ExtensionReport(source_path))
        self.template = FileBrowser("Chọn template", file_filter="JSONL (*.jsonl)")
        self.project = QLineEdit()
        self.project.setPlaceholderText("Ví dụ p132xx. Dùng khi không chọn template.")
        executable = sys.executable
        project_python = Path(__file__).resolve().parents[2] / ".venv-gpu" / "Scripts" / "python.exe"
        if os.environ.get("SILVER_BUNDLED_RUNTIME") != "1" and project_python.is_file():
            executable = str(project_python)
        if os.environ.get("SILVER_BUNDLED_RUNTIME") == "1":
            executable = str(Path(executable).with_name("python.exe"))
        self.python = FileBrowser("Chọn Python xử lý", file_filter="Python (python.exe);;Mọi tệp (*)", initial=executable)
        self.python.setParent(self)
        self.python.hide()
        self.oda = FileBrowser("Tự tìm nếu bỏ trống", file_filter="Ứng dụng (*.exe)")
        self.archive_temp_dir = FileBrowser("Để trống để dùng thư mục tạm mặc định")
        self.archive_temp_dir.setToolTip("Các file giải nén được dọn sau khi xử lý archive.")
        self.tesseract = FileBrowser("Tự tìm nếu bỏ trống · dùng cho PDF scan", file_filter="Ứng dụng (*.exe)")
        self.tesseract_languages = QLineEdit("vie+eng")
        self.vlm = QCheckBox("Sửa lỗi chữ nghi vấn bằng Ollama")
        self.vlm_mode = QComboBox()
        self.vlm_mode.addItem("Tối đa 30 lượt AI cho sửa chữ", 30)
        self.vlm_mode.addItem("Không giới hạn lượt AI", 0)
        self.vlm_mode.setEnabled(False)
        self.vlm.toggled.connect(self.vlm_mode.setEnabled)
        self.vlm_model = QLineEdit()
        self.vlm_model.setPlaceholderText("Mặc định qwen3.5:4b · hoặc nhập tên model local")
        self.vlm_model.setEnabled(False)
        self.vlm.toggled.connect(self.vlm_model.setEnabled)
        self.llm_fix = QCheckBox("LLM gán dấu & tìm chữ khuyết cho chữ OCR tài liệu")
        self.llm_fix.setToolTip("Chạy hai lượt LLM sau OCR: gán dấu tiếng Việt và bù chữ thiếu. "
                                "Chữ có bằng chứng mâu thuẫn được giữ nguyên và gắn cờ xem lại.")
        self.llm_model = QLineEdit()
        self.llm_model.setPlaceholderText("Mặc định qwen3.5:4b · hoặc nhập tên model local")
        self.llm_model.setEnabled(False)
        self.llm_fix.toggled.connect(self.llm_model.setEnabled)
        self.aero = QCheckBox("OCR engine AERO (thử nghiệm) — đọc tài liệu PDF bằng pipeline V2")
        self.aero.setToolTip("AERO tự dùng VietOCR cho tiếng Việt và Tesseract cho chữ khác khi có model. "
                             "PDF vẫn ưu tiên chữ có sẵn. Lỗi OCR sẽ tự fallback về legacy. "
                             "Tắt (mặc định) = legacy Tesseract/VietOCR.")
        self.pdf_semantic = QCheckBox("PDF Semantic Extraction (VLM) cho trang scan của PDF")
        self.pdf_semantic.setToolTip("Trang scan được đọc ngữ nghĩa bởi Qwen local (Ollama) với document memory, "
                                     "template trích xuất và verification bằng model thứ hai. "
                                     "Trang có text gốc giữ nguyên đường đọc cũ và không OCR hai lần. "
                                     "Cần Ollama đang chạy; xem chi tiết ở trang 06 PDF Scan.")
        self.pdf_adaptive = QCheckBox("PDF Adaptive (nhẹ, offline) — trích xuất thích ứng cho mọi PDF, không cần VLM")
        self.pdf_adaptive.setToolTip("Routing từng trang bằng PyMuPDF + Tesseract/AERO sẵn có (native/OCR/hybrid/vector/blank). "
                                     "Tài liệu ≤10 trang và ≤30000 ký tự: giữ toàn bộ nội dung (full extraction); "
                                     "tài liệu dài hơn: tóm tắt trích xuất ngữ nghĩa xác định (semantic extraction). "
                                     "Không gọi Ollama/LLM, không tạo file trung gian. Không dùng chung với PDF Semantic (VLM).")
        self.pdf_adaptive.setChecked(True)
        self.pdf_adaptive.toggled.connect(
            lambda on: self.pdf_semantic.setChecked(False) if on and self.pdf_semantic.isChecked() else None)
        self.pdf_semantic.toggled.connect(
            lambda on: self.pdf_adaptive.setChecked(False) if on and self.pdf_adaptive.isChecked() else None)
        self.word_adaptive = QCheckBox("Word Adaptive (nhẹ, offline) — trích xuất .docx/.docm/.doc theo cấu trúc tài liệu")
        self.word_adaptive.setToolTip("Đọc tuần tự theo thứ tự tài liệu (đoạn, bảng, ảnh/OCR, textbox, chú thích, "
                                      "header/footer, track changes ở chế độ accepted). "
                                      "Tài liệu nhỏ (≤10 trang, ≤30000 ký tự): giữ toàn bộ nội dung; "
                                      "tài liệu lớn hơn: tóm tắt trích xuất ngữ nghĩa xác định. "
                                       "Không gọi Ollama/LLM, không thực thi macro. "
                                       "Tệp .doc cũ cần LibreOffice; ảnh nhúng OCR bằng Tesseract nếu có.")
        self.ppt_adaptive = QCheckBox("PowerPoint Adaptive (nhẹ, offline) — trích xuất .pptx/.pptm/.ppsx theo cấu trúc slide")
        self.ppt_adaptive.setToolTip("Đọc tuần tự từng slide (tiêu đề, chữ, bảng, biểu đồ, nhóm hình, ảnh/OCR, "
                                     "SmartArt, ghi chú diễn giả); bảng quá 100 dòng và biểu đồ quá 200 điểm "
                                     "được profile gọn. Tài liệu ≤30000 ký tự: giữ toàn bộ nội dung; "
                                     "deck dài hơn: tóm tắt trích xuất ngữ nghĩa xác định theo slide. "
                                     "Không gọi Ollama/LLM, không thực thi macro. "
                                     "Tệp .ppt cũ cần LibreOffice; ảnh nhúng OCR bằng Tesseract nếu có.")
        self.text_adaptive = QCheckBox("Text Adaptive (nhẹ, offline) — trích xuất .txt/.log/.slog/.tlog/.err/.wrn/.lst")
        self.text_adaptive.setToolTip("Trích xuất stream một lượt, deterministic, không OCR/LLM. "
                                      "Tệp ≤30000 ký tự đã giải mã: giữ toàn bộ nội dung nguyên văn; "
                                      "tệp dài hơn: hồ sơ có chọn lọc (event/log, chẩn đoán FATAL/ERROR, "
                                      "bảng, tham số, trạng thái, stack trace) kèm thống kê bounded. "
                                      "Tự dò bảng mã (UTF-8/UTF-16/UTF-32/cp1258/cp1252) và che dữ liệu "
                                      "nhạy cảm theo cấu hình của module (chưa có chính sách che toàn app).")
        self.structured_adaptive = QCheckBox("Structured/Code Adaptive (nhẹ, offline) — trích xuất .json/.xml/.yaml/.sql/.html/.py/.js/.sh/.ini/.toml...")
        self.structured_adaptive.setToolTip("Trích xuất deterministic dữ liệu có cấu trúc, mã nguồn, markup và "
                                            "tệp cấu hình; không OCR/LLM, không thực thi code/SQL, không tải "
                                            "tài nguyên ngoài. Tệp ≤30000 ký tự: giữ toàn bộ nội dung; "
                                            "thành phần quá lớn (mảng/bảng/câu lệnh/quy tắc quá 100 phần tử) "
                                            "được profile gọn kèm ví dụ; tệp dài hơn: tóm tắt trích xuất ngữ "
                                            "nghĩa xác định theo nhóm. Che mật khẩu/API key/token/cookie/"
                                            "private key/connection string trước khi ghi (giữ tên trường).")
        self.font_fix = QCheckBox("Agent font: khôi phục chữ hỏng bảng mã cũ (VNI/TCVN3/SHX)")
        self.font_fix.setToolTip("Dò chữ hỏng font từ metadata DWG/PDF và mẫu tự động, rồi khôi phục về Unicode NFC. "
                                 "Chunk không chắc chắn được giữ nguyên và gắn cờ xem lại.")
        self.font_model = QLineEdit()
        self.font_model.setPlaceholderText("Mặc định qwen3.5:4b · hoặc nhập tên model local")
        self.font_model.setEnabled(False)
        self.font_fix.toggled.connect(self.font_model.setEnabled)
        self.file_describe = QCheckBox("Agent mô tả file: ghi mô tả 'file này là gì' vào detail")
        self.file_describe.setToolTip("Mô tả từng file từ nội dung JSONL; khi nội dung kém chất lượng "
                                      "thì đọc lại file thật. Luôn kèm một lượt model kiểm chứng "
                                      "mô tả khớp với ảnh, tên file và thư mục.")
        self.describe_model = QLineEdit()
        self.describe_model.setPlaceholderText("Mặc định qwen3.5:4b · hoặc nhập tên model local")
        self.describe_model.setEnabled(False)
        self.file_describe.toggled.connect(self.describe_model.setEnabled)
        self.semantic_review = QCheckBox("Agent rà ngữ nghĩa cho chunk OCR bị cờ")
        self.semantic_review.setToolTip(
            "Thẩm định các chunk rơi vào edge/conflict/vetoed-terms và manual review; "
            "chỉ áp khi model chắc chắn, giữ nguyên văn bản cũ trong semantic_review.original.")
        self.semantic_model = QLineEdit()
        self.semantic_model.setPlaceholderText("Mặc định qwen3.5:4b · hoặc nhập tên model local")
        self.semantic_model.setEnabled(False)
        self.semantic_review.toggled.connect(self.semantic_model.setEnabled)
        self.similar_files = QCheckBox("Tìm file tương tự cùng folder (trường similar_files)")
        self.similar_files.setToolTip("So khớp tất định tên file (bỏ dấu, tên gần giống) và đuôi file "
                                      "trong cùng folder, không dùng model. Tối đa 5 file tương tự mỗi record.")
        self.device = QComboBox()
        self.device.addItem("CPU", "cpu")
        if os.environ.get("SILVER_BUNDLED_RUNTIME") != "1":
            self.device.addItem("GPU NVIDIA", "gpu")
        self.test_mode = QCheckBox("Chạy thử trực tiếp từ thư mục nguồn, không cần template")
        self.test_limit = QSpinBox()
        self.test_limit.setRange(0, 2147483647)
        self.test_limit.setSpecialValueText("Toàn bộ tệp")
        test_hint = QLabel("Kết quả xem thử được lưu trong output.jsonl.")
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setObjectName("inputScroll")
        self.scroll.setStyleSheet(
            "QScrollArea#inputScroll, QWidget#inputBody { background: white; border: none; }")
        body = QWidget(objectName="inputBody")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 12, 12)
        body_layout.setSpacing(16)
        body_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setVerticalSpacing(14)
        form.setHorizontalSpacing(20)
        body_layout.addLayout(form)
        self.scroll.setWidget(body)
        self.content.addWidget(self.scroll, 1)

        def section(title):
            label = QLabel(title)
            label.setStyleSheet(
                "font-size: 16px; font-weight: 600; color: #183653; "
                "padding-top: 14px; padding-bottom: 6px;")
            form.addRow(label)

        section("Nguồn và template")
        report_button = QPushButton("Thống kê đuôi và xuất CSV chưa có bộ đọc")
        report_button.clicked.connect(self.extension_dialog.show)
        form.addRow("Kiểm kê nguồn", report_button)
        form.addRow("Chế độ test", self.test_mode)
        form.addRow("Số tệp tối đa", self.test_limit)
        form.addRow("", test_hint)
        form.addRow("Template Silver", self.template)
        template_report = QPushButton("Thống kê đuôi trong template")
        template_report.clicked.connect(self.show_template_report)
        form.addRow("", template_report)
        form.addRow("Mã dự án khi quét", self.project)
        section("Công cụ và kiểm tra dữ liệu")
        form.addRow("ODA Converter", self.oda)
        form.addRow("Thư mục giải nén tạm", self.archive_temp_dir)
        self.verify_source = QCheckBox("Kiểm tra SHA-256 nguồn trước và sau khi chạy")
        form.addRow(self.verify_source)
        self.proposed_labels = QCheckBox("Đề xuất nhãn offline (proposed_label_codes)")
        self.proposed_labels.setToolTip("Gán nhãn sau từng lô và lưu báo cáo proposed_labels.csv trong thư mục kết quả.")
        form.addRow(self.proposed_labels)
        default_url = escape(QUrl.fromLocalFile(str(DEFAULT_JOB_TEMP_DIR)).toString())
        default_path = escape(str(DEFAULT_JOB_TEMP_DIR))
        default_hint = QLabel(f'Để trống sẽ dùng thư mục tạm dưới <a href="{default_url}">{default_path}</a>.')
        default_hint.setWordWrap(True)
        default_hint.setOpenExternalLinks(True)
        form.addRow("", default_hint)
        section("Nhận dạng văn bản (OCR)")
        form.addRow("Thiết bị OCR", self.device)
        form.addRow("Tesseract (tùy chọn)", self.tesseract)
        form.addRow("Ngôn ngữ Tesseract", self.tesseract_languages)
        if os.environ.get("SILVER_BUNDLED_RUNTIME") != "1":
            form.addRow("OCR engine AERO", self.aero)
        form.addRow(self.pdf_semantic)
        form.addRow(self.pdf_adaptive)
        form.addRow(self.word_adaptive)
        form.addRow(self.ppt_adaptive)
        form.addRow(self.text_adaptive)
        form.addRow(self.structured_adaptive)
        section("AI và tùy chọn bổ sung")
        form.addRow("Ảnh độc lập", QLabel("Tự động tạo mô tả bằng Qwen và SigLIP2 • Không OCR"))
        form.addRow("AI sửa chữ", self.vlm)
        form.addRow("Model Ollama", self.vlm_model)
        form.addRow("Ngân sách AI", self.vlm_mode)
        form.addRow("LLM sửa dấu OCR", self.llm_fix)
        form.addRow("Model LLM sửa dấu", self.llm_model)
        form.addRow("Agent sửa font", self.font_fix)
        form.addRow("Model LLM sửa font", self.font_model)
        form.addRow("Agent mô tả file", self.file_describe)
        form.addRow("Model mô tả file", self.describe_model)
        form.addRow(self.semantic_review)
        form.addRow("Model rà ngữ nghĩa", self.semantic_model)
        form.addRow(self.similar_files)
        from core.ai.agents import ROLES
        from core.ai.ai_client import DEFAULT_MODEL, OllamaClient
        self.agent_dialog = QDialog(self)
        self.agent_dialog.setWindowTitle("Agent văn bản · Ollama local")
        layout = QVBoxLayout(self.agent_dialog)
        self.agent_roles = {}
        self.agent_button = QPushButton("Thiết lập Agent · Đang tắt")
        form.addRow("AI sau mỗi lô", self.agent_button)
        self.agent_button.clicked.connect(self.agent_dialog.open)
        self.agent_model = QLineEdit(DEFAULT_MODEL)
        layout.addWidget(QLabel("Model Ollama trên máy"))
        layout.addWidget(self.agent_model)
        self.agent_limit = QSpinBox()
        self.agent_limit.setRange(0, 1000000)
        self.agent_limit.setValue(500)
        layout.addWidget(QLabel("Số lượt tối đa mỗi lô (0 = không giới hạn)"))
        layout.addWidget(self.agent_limit)
        def update_agents():
            count = sum(box.isChecked() for box in self.agent_roles.values())
            text = f"{count} vai trò" if count else "Đang tắt"
            self.agent_button.setText("Thiết lập Agent · " + text)
        for role, title in ROLES.items():
            box = self.agent_roles[role] = QCheckBox(title)
            layout.addWidget(box)
            box.toggled.connect(update_agents)
        layout.addWidget(QLabel("Rà soát nhãn tự bật đề xuất nhãn offline cho job."))
        test = QPushButton("Kiểm tra kết nối")
        message = QLabel()
        message.setWordWrap(True)
        def check_model():
            try:
                OllamaClient(self.agent_model.text().strip()).check(vision=False)
                message.setText("Model local sẵn sàng.")
            except Exception as exc:
                message.setText(str(exc))
        test.clicked.connect(check_model)
        layout.addWidget(test)
        layout.addWidget(message)
        close = QPushButton("Xong")
        close.clicked.connect(self.agent_dialog.accept)
        layout.addWidget(close)

        self.preview_status = QLabel()
        self.preview_status.setWordWrap(True)
        self.table = FileTable()
        self.template.field.textChanged.connect(self.clear_preview)
        preview_button = QPushButton("Xem trước template")
        preview_button.clicked.connect(self.preview)
        self.table.setMinimumHeight(220)
        body_layout.addWidget(preview_button)
        body_layout.addWidget(self.preview_status)
        body_layout.addWidget(self.table)
        body_layout.addStretch()
        footer = QHBoxLayout()
        back = QPushButton("←  Quay lại nguồn")
        back.clicked.connect(go_back)
        footer.addWidget(back)
        footer.addStretch()
        forward = QPushButton("Tiếp tục  →", objectName="run")
        forward.clicked.connect(go_next)
        footer.addWidget(forward)
        self.content.addLayout(footer)
        def show_test_mode(enabled):
            form.setRowVisible(self.test_limit, enabled)
            form.setRowVisible(test_hint, enabled)
            form.setRowVisible(self.template, not enabled)
            form.setRowVisible(template_report, not enabled)
            form.setRowVisible(self.project, not enabled)
            preview_button.setVisible(not enabled)
            self.preview_status.setVisible(not enabled)
            self.table.setVisible(not enabled)

        self.test_mode.toggled.connect(show_test_mode)
        show_test_mode(False)

    def clear_preview(self):
        self.table.setRowCount(0)
        self.preview_status.clear()

    def preview(self):
        self.preview_status.setText(self.table.preview(self.template.text()))

    def show_template_report(self):
        template = self.template.text()
        if not template:
            self.preview_status.setText("Chọn template JSONL để thống kê.")
            return
        try:
            rows, invalid, excluded, missing_files = summarize_template(Path(template))
        except (OSError, ValueError, ImportError) as error:
            self.preview_status.setText(f"Không thống kê được template. {error}")
            return

        missing = [extension for extension, _, _ in rows if extension in missing_files]
        dialog = QDialog(self)
        dialog.setWindowTitle("Thống kê đuôi trong template")
        dialog.resize(720, 460)
        layout = QVBoxLayout(dialog)
        summary = QLabel(
            f"{sum(row[1] for row in rows):,} bản ghi · {len(rows):,} nhóm đuôi · "
            f"{len(missing):,} đuôi chưa có bộ đọc ({sum(map(len, missing_files.values())):,} bản ghi). "
            f"Dòng lỗi: {invalid:,} · Loại trừ theo cấu hình: {excluded:,}."
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)
        tabs = QTabWidget()
        all_extensions = QTableWidget(0, 3)
        all_extensions.setHorizontalHeaderLabels(("Đuôi tệp", "Số bản ghi", "Khả năng xử lý"))
        self.fill_report_table(all_extensions, rows)
        tabs.addTab(all_extensions, "Tất cả")

        missing_tab = QWidget()
        missing_layout = QVBoxLayout(missing_tab)
        extension_filter = QComboBox()
        extension_filter.addItem("Tất cả đuôi chưa có bộ đọc")
        for extension in missing:
            extension_filter.addItem(f"{extension} ({len(missing_files[extension]):,})", extension)
        extension_filter.setEnabled(bool(missing))
        missing_layout.addWidget(extension_filter)
        files = QTableWidget(0, 3)
        files.setHorizontalHeaderLabels(("Đuôi tệp", "Tên tệp", "Đường dẫn trong template"))
        missing_layout.addWidget(files)
        tabs.addTab(missing_tab, "Chưa có bộ đọc")

        def show_missing_files():
            selected = extension_filter.currentData()
            records = [
                (extension, name, path)
                for extension in ([selected] if selected else missing)
                for name, path in missing_files[extension]
            ]
            self.fill_report_table(files, records)

        extension_filter.currentIndexChanged.connect(show_missing_files)
        show_missing_files()
        for title, status in (
            ("Có luồng xử lý", "Có luồng xử lý"),
            ("Chuyển đổi / OCR", "Có luồng chuyển đổi hoặc OCR"),
            ("Cần kiểm tra header", "Cần kiểm tra header tệp nguồn"),
            ("Cần tệp ETABS", "Cần mô hình hoặc log ETABS cùng tên"),
        ):
            records = [row for row in rows if row[2] == status]
            table = QTableWidget(0, 3)
            table.setHorizontalHeaderLabels(("Đuôi tệp", "Số bản ghi", "Khả năng xử lý"))
            self.fill_report_table(table, records)
            tabs.addTab(table, f"{title} ({len(records)})")
        layout.addWidget(tabs)
        dialog.exec()

    @staticmethod
    def fill_report_table(table, records):
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        table.setRowCount(len(records))
        for index, record in enumerate(records):
            for column, value in enumerate(record):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                table.setItem(index, column, item)
