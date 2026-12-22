from pathlib import PureWindowsPath

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget


class ProgressPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("jobProgress")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.status = QLabel("Sẵn sàng")
        self.status.setObjectName("status")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setValue(0)
        self.total = 0
        self.done = 0
        self.project_state = None
        self.project_start = 0
        self.count = QLabel()
        self.count.setObjectName("progressCount")
        self.queue = QLabel()
        self.queue.setTextFormat(Qt.TextFormat.PlainText)
        self.queue.setWordWrap(True)
        self.project = QLabel()
        self.project.setTextFormat(Qt.TextFormat.PlainText)
        self.project.setWordWrap(True)
        self.folder = QLabel()
        self.folder.setTextFormat(Qt.TextFormat.PlainText)
        self.folder.setWordWrap(True)
        self.current = QLabel()
        self.current.setTextFormat(Qt.TextFormat.PlainText)
        self.current.setWordWrap(True)
        self.destination = QLabel()
        self.destination.setTextFormat(Qt.TextFormat.PlainText)
        self.destination.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.saved_jsonl = QLabel()
        self.saved_jsonl.setTextFormat(Qt.TextFormat.PlainText)
        self.saved_jsonl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.ai_file = QLabel()
        self.ai_file.setTextFormat(Qt.TextFormat.PlainText)
        self.ai_file.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.addWidget(self.status)
        layout.addWidget(self.count)
        layout.addWidget(self.bar)
        layout.addWidget(self.queue)
        layout.addWidget(self.project)
        layout.addWidget(self.folder)
        layout.addWidget(self.destination)
        layout.addWidget(self.saved_jsonl)
        layout.addWidget(self.ai_file)
        layout.addWidget(self.current)

    def update_status(self, message, *, running=False, success=False):
        self.status.setText(message)
        if running and not self.total:
            self.bar.setRange(0, 0)
        elif not running and not self.total:
            self.bar.setRange(0, 100)
            self.bar.setValue(0)
        if not running:
            self.current.clear()
            self.folder.clear()
            self.show_destination(None)
            self.ai_file.clear()

    def start(self):
        self.total = self.done = 0
        self.count.clear()
        self.queue.clear()
        self.project.clear()
        self.project_state = None
        self.saved_jsonl.clear()
        self.saved_jsonl.setToolTip("")
        self.ai_file.clear()
        self.current.clear()
        self.folder.clear()
        self.show_destination(None)
        self.update_status("Đang chuẩn bị danh sách tệp…", running=True)

    def receive(self, data):
        event = data.get("event")
        if event == "job":
            self.total = data["total"]
            self.done = data["done"]
            self.bar.setRange(0, self.total)
            self.show_count()
        elif event == "batch":
            count = f" · {data['files']:,} tệp" if 'files' in data else ""
            self.status.setText(f"Lô {data['number']}/{data['total']} · {data['group']}{count}")
            self.show_destination(None)
            self.ai_file.clear()
            project = data.get("project")
            self.folder.setText(f"Dự án: {project}" if project else "")
            self.current.setText("Đang chuẩn bị bộ đọc…")
        elif event == "queue":
            self.queue.setText(
                f"Hàng đợi ưu tiên · Tổng {data.get('total_files', 0):,} tệp · "
                f"Hoàn tất {data.get('COMPLETED', 0):,} · Đang xử lý {data.get('PROCESSING', 0):,} · "
                f"Chờ {data.get('PENDING', 0):,} · Hoãn {data.get('DEFERRED', 0):,} · "
                f"Lỗi {data.get('FAILED', 0):,}"
            )
        elif event == "batch_processing":
            phase = " · pha hoãn (nặng)" if data.get("phase") == "defer" else ""
            priority = data.get("priority") or "?"
            cost = data.get("estimated_cost") or 0
            self.current.setText(
                f"Đang xử lý lô {data.get('batch')} · Priority {priority} · "
                f"Chi phí ước lượng {cost}{phase}"
            )
        elif event == "project":
            self.project_state = data
            self.project_start = self.done
            self.show_project_count()
        elif event == "writing":
            self.show_destination(data.get("path"))
        elif event == "jsonl_saved":
            path = PureWindowsPath(data["path"])
            self.saved_jsonl.setText(f"JSONL vừa lưu xong: {path.name} · {path.parent.parent.name}/{path.parent.name}")
            self.saved_jsonl.setToolTip(str(path))
        elif event == "file_start":
            folder = data.get("folder")
            self.folder.setText(f"Thư mục nguồn: {folder}" if folder else "Chưa định vị được thư mục nguồn của tệp")
            self.current.setText(f"Đang đọc: {data.get('name') or 'Tệp chưa có tên'}")
        elif event == "file_done":
            self.done = min(self.done + 1, self.total)
            self.show_count()
        elif event == "finalize_batch":
            self.current.setText("Đang tổng hợp và hoàn thiện kết quả của lô…")
            self.show_destination(data.get("path"), "Kết quả lô")
        elif event == "vlm":
            self.current.setText("Ollama đang bổ sung mô tả cho ảnh thiếu nội dung…")
            self.show_destination(data.get("path"), "Tệp tạm AI", data.get("target"))
        elif event == "vlm_file_start":
            self.ai_file.setText(f"AI đang xét: {data.get('name') or 'Tệp chưa có tên'}")
        elif event == "vlm_files":
            self.current.setText(
                f"AI lô này · Đã xét {data.get('eligible', 0)}/{data['total']} ảnh · "
                f"Mô tả {data.get('described', 0)} · Cache {data.get('cache_hits', 0)} · "
                f"Không rõ {data.get('abstained', 0)} · Lỗi {data.get('errors', 0)} · "
                f"Vượt hạn mức {data.get('skipped_limit', 0)}"
            )
        elif event == "agent":
            saved, total = data["saved"], data["total"]
            quota = data["limit"] or "∞"
            self.status.setText(f"Lô {data['batch']}/{data['batches']} · AI đã lưu {saved}/{total} "
                                f"({saved/max(total, 1):.1%})")
            name = data["name"]
            if data["member"]:
                name += " → " + data["member"]
            self.ai_file.setText(f"{name} · {data['seconds']} giây" if name else "")
            self.current.setText(f"{data['stage']} · {data['message']} · Gọi {data['calls']}/{quota} "
                                 f"· Cache {data['hits']}")
            self.folder.clear()
            self.show_destination(None)
        elif event == "export":
            self.status.setText("Đang xuất kết quả")
            self.folder.clear()
            self.ai_file.clear()
            self.show_destination(data.get("path"), "Đích xuất")
            self.current.setText("Đang tổng hợp bản ghi và báo cáo lỗi…")

    def show_destination(self, path, title="Đang ghi", target=None):
        self.destination.setText(f"{title}: {PureWindowsPath(path).name}" if path else "")
        self.destination.setToolTip(f"{path}\nKết quả: {target}" if target else (path or ""))

    def show_count(self):
        self.bar.setValue(self.done)
        percent = 100 * self.done // self.total if self.total else 0
        self.count.setText(f"{self.done:,} / {self.total:,} tệp đã qua bước đọc · {percent}%")
        self.show_project_count()

    def show_project_count(self):
        if self.project_state is None:
            return
        data = self.project_state
        total = data.get("files", 0)
        saved = data.get("files_saved", 0)
        read = min(total, saved + self.done - self.project_start)
        self.project.setText(
            f"Dự án {data['number']}/{data['total']} · {data['name']} · "
            f"{read:,}/{total:,} tệp đã đọc · {data['done']}/{data['batches']} lô đã lưu"
        )
