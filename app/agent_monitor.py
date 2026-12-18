"""Read an existing job without connecting to its worker or opening its database."""
import json
from pathlib import Path
import sys
import time

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication, QLabel, QPlainTextEdit, QProgressBar, QVBoxLayout, QWidget

from core.ai.agents import ROLES


class Monitor(QWidget):
    def __init__(self, root):
        super().__init__()
        self.root = root
        self.path = None
        self.setWindowTitle("Silver · Theo dõi Agent")
        self.resize(820, 430)
        layout = QVBoxLayout(self)
        self.title = QLabel(root.name)
        self.count = QLabel()
        self.bar = QProgressBar()
        self.latest = QLabel("Đang tìm nhật ký…")
        self.latest.setWordWrap(True)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        for widget in (self.title, self.count, self.bar, self.latest, self.log):
            layout.addWidget(widget)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(3000)
        self.refresh()

    def refresh(self):
        try:
            path = max(self.root.rglob("ai_audit.jsonl"), key=lambda p: p.stat().st_mtime, default=None)
            if not path:
                self.latest.setText("Chưa có nhật ký Agent.")
                return
            stat = path.stat()
            if path != self.path or stat.st_size < self.offset:
                source = path.with_name("labels.input.jsonl")
                if not source.exists():
                    source = path.with_name("silver_filled.jsonl")
                with source.open("rb") as stream:
                    self.total = sum(1 for _ in stream)
                self.offset = self.done = self.calls = self.review = 0
                self.path = path
                self.title.setText(f"{self.root.name}   /   {path.parent.parent.name}   /   {path.parent.name}")
                self.log.clear()
            lines = []
            with path.open("rb") as stream:
                stream.seek(self.offset)
                while raw := stream.readline():
                    if not raw.endswith(b"\n"):
                        break
                    self.offset = stream.tell()
                    try:
                        item = json.loads(raw)
                    except ValueError:
                        continue
                    role = item.get("role")
                    state = item.get("state")
                    if state == "done":
                        self.done += 1
                        self.review += bool(item.get("review"))
                    self.calls = max(self.calls, item.get("call", 0))
                    status = {"called": "Đã gọi", "done": "Đã xét", "accepted": "Đã sửa",
                              "rejected": "Từ chối", "invalid": "Sai định dạng",
                              "unresolved": "Cần kiểm tra", "limit": "Hết hạn mức"}.get(state, state)
                    lines.append(f"{Path(item.get('file', '')).name}   ·   {ROLES.get(role, 'Tệp')}   ·   {status}")
            if lines:
                self.log.appendPlainText("\n".join(lines[-500:]))
            self.bar.setRange(0, self.total)
            self.bar.setValue(min(self.done, self.total))
            self.count.setText(f"Đã xét {self.done}/{self.total}   ·   Lượt gọi {self.calls}   ·   Cần xem lại {self.review}")
            age = max(0, int(time.time() - stat.st_mtime))
            self.latest.setText(f"Nhật ký Agent gần nhất cách đây {age} giây. "
                                "Số đếm dựa trên log, có thể trùng nếu chạy lại.")
        except OSError as exc:
            self.latest.setText(str(exc))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Monitor(Path(sys.argv[1]))
    window.show()
    sys.exit(app.exec())
