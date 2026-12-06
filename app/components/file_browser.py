from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLineEdit, QPushButton, QWidget


class FileBrowser(QWidget):
    def __init__(self, hint, *, file_filter=None, initial=""):
        super().__init__()
        self.hint = hint
        self.file_filter = file_filter
        self.field = QLineEdit(initial)
        self.field.setPlaceholderText(hint)
        button = QPushButton("Tải file…" if file_filter else "Chọn thư mục…")
        button.clicked.connect(self.browse)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.field, 1)
        row.addWidget(button)

    def text(self):
        return self.field.text().strip()

    def browse(self):
        if self.file_filter:
            path, _ = QFileDialog.getOpenFileName(self, self.hint, self.text(), self.file_filter)
        else:
            path = QFileDialog.getExistingDirectory(self, self.hint, self.text())
        if path:
            self.field.setText(str(Path(path)))
