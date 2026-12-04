from queue import Empty, SimpleQueue
from threading import Thread

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from app.components.file_browser import FileBrowser
from app.pages import Page
from core.source.smb_client import connect_share, ping_share


class SourcePage(Page):
    def __init__(self, go_next):
        super().__init__("Nguồn dữ liệu")
        self.mode = QComboBox()
        self.mode.addItems(("Thư mục local", "Máy chủ tệp (SMB)"))
        self.form().addRow("Loại nguồn", self.mode)
        self.sources = QStackedWidget()
        self.source = FileBrowser("Chọn thư mục tài liệu gốc")
        self.sources.addWidget(self.source)
        network = QWidget()
        layout = QVBoxLayout(network)
        layout.setContentsMargins(0, 0, 0, 0)
        self.share = FileBrowser(r"\\máy-chủ\share\thư-mục")
        self.username = QLineEdit()
        self.username.setPlaceholderText(r"DOMAIN\tài-khoản · để trống để dùng phiên Windows")
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.setPlaceholderText("Mật khẩu SMB")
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
        self.network_status.setWordWrap(True)
        layout.addWidget(self.network_status)
        self.sources.addWidget(network)
        self.content.addWidget(self.sources)
        self.mode.currentIndexChanged.connect(self.sources.setCurrentIndex)
        self.content.addStretch()
        self.actions(right=(("Tiếp tục", go_next),))

        self.results = SimpleQueue()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.show_network_result)

    def source_path(self):
        return self.share.text() if self.mode.currentIndex() else self.source.text()

    def check_network(self, login):
        path = self.share.text()
        username = self.username.text().strip() if login else ""
        password = self.password.text() if login else ""
        if login:
            self.password.clear()
        self.ping_button.setEnabled(False)
        self.connect_button.setEnabled(False)
        self.network_status.setText("Đang kiểm tra…")

        def check():
            try:
                if login:
                    connect_share(path, username, password)
                    message = f"Đã xác nhận quyền đọc: {path}"
                elif ping_share(path):
                    message = "Máy chủ phản hồi ping. Bấm Kiểm tra kết nối để xác nhận quyền đọc SMB."
                else:
                    message = "Máy chủ không phản hồi ping. Vẫn có thể thử kiểm tra kết nối SMB."
            except (OSError, ValueError, TimeoutError) as error:
                message = f"Kiểm tra thất bại: {error}"
            except Exception:
                message = "Không hoàn tất được kiểm tra mạng."
            self.results.put(message)

        Thread(target=check, daemon=True).start()
        self.timer.start()

    def show_network_result(self):
        try:
            message = self.results.get_nowait()
        except Empty:
            return
        self.timer.stop()
        self.network_status.setText(message)
        self.ping_button.setEnabled(True)
        self.connect_button.setEnabled(True)
