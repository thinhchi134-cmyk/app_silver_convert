from os import scandir
from queue import Empty, SimpleQueue
from threading import Event, Thread

from PySide6.QtCore import QLocale, Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QRadioButton,
    QHeaderView, QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from app.components.extension_report import ExtensionReport
from app.components.file_browser import FileBrowser
from app.pages import Page
from core.source.folder_sizes import child_directories, folder_size
from core.source.smb_client import connect_share, ping_share


class SourceChoice(QRadioButton):
    def hitButton(self, position):
        return self.rect().contains(position)


class SourcePage(Page):
    def __init__(self, go_next):
        super().__init__("Nguồn dữ liệu")
        panel = QFrame(objectName="sourcePanel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(14, 14, 14, 14)
        panel_layout.setSpacing(14)
        choices = QHBoxLayout()
        self.local_mode = SourceChoice("Thư mục local\nChọn thư mục trên máy tính.")
        self.smb_mode = SourceChoice("Máy chủ SMB\nKết nối thư mục chia sẻ trên mạng.")
        self.source_modes = QButtonGroup(self)
        for index, choice in enumerate((self.local_mode, self.smb_mode)):
            self.source_modes.addButton(choice, index)
            choice.setObjectName("sourceChoice")
            choice.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            choices.addWidget(choice, 1)
        panel_layout.addLayout(choices)

        self.sources = QStackedWidget()
        self.source = FileBrowser("Chọn thư mục tài liệu gốc")
        local = QWidget()
        local_layout = QVBoxLayout(local)
        local_layout.setContentsMargins(0, 0, 0, 0)
        local_layout.addWidget(QLabel("Đường dẫn thư mục"))
        local_layout.addWidget(self.source)
        self.local_button = QPushButton("Kiểm tra quyền đọc")
        self.local_button.clicked.connect(self.check_local)
        local_layout.addWidget(self.local_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.local_status = QLabel("Chọn thư mục để kiểm tra quyền đọc.")
        local_layout.addWidget(self.local_status)
        local_layout.addStretch()
        self.sources.addWidget(local)
        network = QWidget()
        layout = QVBoxLayout(network)
        layout.setContentsMargins(0, 0, 0, 0)
        self.share = FileBrowser(r"\\máy-chủ\share\thư-mục")
        self.username = QLineEdit()
        self.username.setPlaceholderText(r"DOMAIN\tài-khoản · để trống để dùng phiên Windows")
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.setPlaceholderText("Mật khẩu SMB")
        layout.addWidget(QLabel("Đường dẫn thư mục chia sẻ"))
        layout.addWidget(self.share)
        layout.addWidget(self.username)
        layout.addWidget(self.password)
        actions = QHBoxLayout()
        self.ping_button = QPushButton("Ping máy chủ")
        self.connect_button = QPushButton("Đăng nhập / Kiểm tra kết nối")
        self.ping_button.clicked.connect(lambda: self.check_network(False))
        self.connect_button.clicked.connect(lambda: self.check_network(True))
        actions.addWidget(self.ping_button)
        actions.addWidget(self.connect_button)
        layout.addLayout(actions)
        self.network_status = QLabel("Nhập đường dẫn UNC đến thư mục được chia sẻ.")
        layout.addWidget(self.network_status)
        layout.addStretch()
        self.sources.addWidget(network)

        for status in (self.local_status, self.network_status):
            status.setObjectName("sourceNotice")
            status.setTextFormat(Qt.TextFormat.PlainText)
            status.setWordWrap(True)

        info = QFrame(objectName="sourceInfo")
        info_layout = QVBoxLayout(info)
        info_layout.addWidget(QLabel("Thông tin nguồn", objectName="sourceInfoTitle"))
        fields = QFormLayout()
        fields.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.info_type = QLabel()
        self.info_path = QLineEdit(readOnly=True)
        self.info_path.setPlaceholderText("Chưa chọn")
        self.info_access = QLabel()
        fields.addRow("Loại nguồn", self.info_type)
        fields.addRow("Đường dẫn", self.info_path)
        fields.addRow("Quyền đọc", self.info_access)
        info_layout.addLayout(fields)
        columns = QHBoxLayout()
        columns.setSpacing(14)
        columns.addWidget(self.sources, 2)
        columns.addWidget(info, 1, Qt.AlignmentFlag.AlignTop)
        panel_layout.addLayout(columns)
        self.content.addWidget(panel)
        self.folder_panel = QWidget()
        folder_layout = QVBoxLayout(self.folder_panel)
        folder_layout.setContentsMargins(0, 0, 0, 0)
        self.folder_status = QLabel("Kiểm tra kết nối SMB để xem thư mục con.")
        self.folder_status.setTextFormat(Qt.TextFormat.PlainText)
        folder_layout.addWidget(self.folder_status)
        self.folder_table = QTableWidget(0, 4)
        self.folder_table.setHorizontalHeaderLabels(("Thư mục con", "Số tệp", "Dung lượng", "Trạng thái"))
        self.folder_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.folder_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        folder_layout.addWidget(self.folder_table)
        self.folder_panel.hide()
        self.content.addWidget(self.folder_panel, 2)
        self.folder_results = SimpleQueue()
        self.folder_cancel = Event()
        self.folder_timer = QTimer(self, interval=100)
        self.folder_timer.timeout.connect(self.show_folder_results)
        self.destroyed.connect(lambda: self.folder_cancel.set())
        self.extension_report = ExtensionReport(self.source_path)
        self.content.addWidget(self.extension_report, 1)
        next_button = QPushButton("Tiếp tục  →", objectName="run")
        next_button.clicked.connect(go_next)
        self.content.addWidget(next_button, alignment=Qt.AlignmentFlag.AlignRight)

        self.source_modes.idToggled.connect(self.select_source)
        self.source.field.textChanged.connect(self.reset_local)
        self.share.field.textChanged.connect(self.reset_network)
        self.username.textChanged.connect(self.reset_network)
        self.local_mode.setChecked(True)

        self.results = SimpleQueue()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.show_network_result)

    def source_path(self):
        return self.share.text() if self.smb_mode.isChecked() else self.source.text()

    def select_source(self, index, checked):
        if checked:
            self.sources.setCurrentIndex(index)
            self.folder_panel.setVisible(index == 1)
            self.refresh_info()

    def refresh_info(self):
        local = self.sources.currentIndex() == 0
        notice = self.local_status if local else self.network_status
        path = self.source.text() if local else self.share.text()
        self.info_type.setText("Thư mục local" if local else "Máy chủ SMB")
        self.info_path.setText(path)
        self.info_path.setCursorPosition(0)
        self.info_path.setToolTip(path)
        self.info_access.setText("Đã xác nhận" if notice.property("tone") == "success" else "Chưa xác nhận")

    def set_notice(self, notice, message, tone=""):
        notice.setText(message)
        notice.setProperty("tone", tone)
        notice.style().unpolish(notice)
        notice.style().polish(notice)
        self.refresh_info()

    def reset_local(self):
        self.set_notice(self.local_status, "Chọn thư mục để kiểm tra quyền đọc.")

    def reset_network(self):
        self.reset_folder_scan()
        self.set_notice(self.network_status, "Nhập đường dẫn UNC và kiểm tra kết nối SMB.")

    def check_local(self):
        path = self.source.text()
        if not path:
            self.set_notice(self.local_status, "Hãy chọn thư mục trước khi kiểm tra.", "error")
            return
        try:
            with scandir(path) as entries:
                next(entries, None)
        except OSError as error:
            self.set_notice(self.local_status, f"Không đọc được thư mục. {error}", "error")
        else:
            self.set_notice(self.local_status, "Có quyền đọc thư mục.", "success")

    def check_network(self, login):
        path = self.share.text()
        username = self.username.text().strip() if login else ""
        password = self.password.text() if login else ""
        if login:
            self.password.clear()
        self.ping_button.setEnabled(False)
        self.connect_button.setEnabled(False)
        self.set_notice(self.network_status, "Đang kiểm tra…")
        checked_account = self.username.text()

        def check():
            tone = ""
            try:
                if login:
                    connect_share(path, username, password)
                    message = f"Đã xác nhận quyền đọc: {path}"
                    tone = "success"
                elif ping_share(path):
                    message = "Máy chủ phản hồi ping. Bấm Kiểm tra kết nối để xác nhận quyền đọc SMB."
                else:
                    message = "Máy chủ không phản hồi ping. Vẫn có thể thử kiểm tra kết nối SMB."
            except (OSError, ValueError, TimeoutError) as error:
                message = f"Kiểm tra thất bại: {error}"
                tone = "error"
            except Exception:
                message = "Không hoàn tất được kiểm tra mạng."
                tone = "error"
            self.results.put((path, checked_account, message, tone, login))

        Thread(target=check, daemon=True).start()
        self.timer.start()

    def show_network_result(self):
        try:
            path, account, message, tone, login = self.results.get_nowait()
        except Empty:
            return
        self.timer.stop()
        if path == self.share.text() and account == self.username.text():
            self.set_notice(self.network_status, message, tone)
            if login and tone == "success":
                self.scan_folders(path)
            elif login:
                self.reset_folder_scan()
        self.ping_button.setEnabled(True)
        self.connect_button.setEnabled(True)

    def reset_folder_scan(self):
        self.folder_cancel.set()
        self.folder_timer.stop()
        self.folder_table.setRowCount(0)
        self.folder_status.setText("Kiểm tra kết nối SMB để xem thư mục con.")

    def scan_folders(self, root):
        self.reset_folder_scan()
        cancel = self.folder_cancel = Event()
        results = self.folder_results = SimpleQueue()
        self.folder_status.setText("Đang lấy danh sách thư mục con…")

        def scan():
            try:
                folders = child_directories(root)
            except OSError as error:
                results.put(("error", str(error)))
                return
            results.put(("folders", folders))
            for index, (_, path) in enumerate(folders):
                if cancel.is_set():
                    return
                results.put(("size", (index, *folder_size(path, cancel.is_set))))
            results.put(("done", None))

        Thread(target=scan, daemon=True).start()
        self.folder_timer.start()

    def show_folder_results(self):
        for _ in range(100):
            try:
                kind, data = self.folder_results.get_nowait()
            except Empty:
                return
            if kind == "folders":
                self.folder_table.setRowCount(len(data))
                for row, (name, path) in enumerate(data):
                    item = QTableWidgetItem(name)
                    item.setToolTip(path)
                    self.folder_table.setItem(row, 0, item)
                    self.folder_table.setItem(row, 3, QTableWidgetItem("Đang chờ tính"))
                self.folder_status.setText(f"{len(data):,} thư mục con · Đang tính số tệp và dung lượng…")
            elif kind == "size":
                row, count, size, errors = data
                self.folder_table.setItem(row, 1, QTableWidgetItem(f"{count:,}"))
                item = QTableWidgetItem(QLocale().formattedDataSize(size))
                item.setToolTip(f"{size:,} byte")
                self.folder_table.setItem(row, 2, item)
                status = f"Chưa đủ · {errors:,} lỗi truy cập" if errors else "Đã tính"
                self.folder_table.setItem(row, 3, QTableWidgetItem(status))
                self.folder_status.setText(f"Đã tính {row + 1:,}/{self.folder_table.rowCount():,} thư mục con.")
            else:
                if kind == "error":
                    self.folder_status.setText(f"Không liệt kê được thư mục con. {data}")
                else:
                    self.folder_status.setText(f"{self.folder_table.rowCount():,} thư mục con")
                self.folder_timer.stop()
                return
