from pathlib import PureWindowsPath

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QLabel, QTableView, QVBoxLayout, QWidget

from core.processing.job_state import ERROR_STATES


class RecordTableModel(QAbstractTableModel):
    def __init__(self, headers, keys):
        super().__init__()
        self.headers = headers
        self.keys = keys
        self.rows = []
        self.positions = {}

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]

    def data(self, index, role):
        if not index.isValid():
            return None
        row = self.rows[index.row()][1]
        key = self.keys[index.column()]
        value = row.get(key) or ""
        if role == Qt.ItemDataRole.DisplayRole:
            return PureWindowsPath(value).name if key == "path" and value else value
        if role == Qt.ItemDataRole.ToolTipRole:
            return (row.get("detail") or value) if key == "status" else value
        if role == Qt.ItemDataRole.UserRole:
            return value

    def put(self, key, row, *, append=True):
        position = self.positions.get(key)
        if position is not None:
            self.rows[position] = (key, row)
            self.dataChanged.emit(self.index(position, 0), self.index(position, len(self.keys) - 1))
        elif append:
            position = len(self.rows)
            self.beginInsertRows(QModelIndex(), position, position)
            self.positions[key] = position
            self.rows.append((key, row))
            self.endInsertRows()
        return position

    def remove(self, key):
        position = self.positions.get(key)
        if position is None:
            return
        self.beginRemoveRows(QModelIndex(), position, position)
        self.rows.pop(position)
        del self.positions[key]
        for index in range(position, len(self.rows)):
            self.positions[self.rows[index][0]] = index
        self.endRemoveRows()

    def clear(self):
        self.beginResetModel()
        self.rows.clear()
        self.positions.clear()
        self.endResetModel()


class RecordTables(QWidget):
    def __init__(self):
        super().__init__()
        self.written = RecordTableModel(
            ("Tệp", "Đường dẫn nguồn", "JSONL", "Trạng thái"),
            ("name", "source", "path", "status"),
        )
        self.errors = RecordTableModel(
            ("Tệp", "Đường dẫn nguồn", "Bước", "Lý do"),
            ("name", "source", "stage", "detail"),
        )
        self.written_title = QLabel("Bản ghi đã ghi · 0")
        self.saved_before_start = 0
        self.error_title = QLabel("Tệp gặp lỗi · 0")
        self.written_view = self.make_table(self.written)
        self.error_view = self.make_table(self.errors)
        self.written_view.setFixedHeight(self.written_view.horizontalHeader().sizeHint().height() + 10 * 22 + 20)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.written_title)
        layout.addWidget(self.written_view)
        layout.addWidget(self.error_title)
        layout.addWidget(self.error_view, 1)

    @staticmethod
    def make_table(model):
        view = QTableView()
        view.setModel(model)
        view.verticalHeader().hide()
        view.verticalHeader().setDefaultSectionSize(22)
        view.setWordWrap(False)
        view.setAlternatingRowColors(True)
        view.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        for column, width in enumerate((130, 235, 185, 140)):
            view.setColumnWidth(column, width)
        copy = QShortcut(QKeySequence.StandardKey.Copy, view)
        copy.activated.connect(lambda: RecordTables.copy_cell(view))
        return view

    @staticmethod
    def copy_cell(view):
        value = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        if value:
            QApplication.clipboard().setText(str(value))

    def reset(self):
        self.written.clear()
        self.errors.clear()
        self.saved_before_start = 0
        self.written_title.setText("Bản ghi đã ghi · 0")
        self.error_title.setText("Tệp gặp lỗi · 0")

    @staticmethod
    def put(view, model, key, data, *, append=True):
        bar = view.verticalScrollBar()
        follow = bar.value() == bar.maximum()
        model.put(key, data, append=append)
        if follow and append:
            view.scrollToBottom()

    def receive(self, data):
        event = data.get("event")
        if event == "job":
            self.saved_before_start = data["done"]
            self.refresh_count()
            return
        if event not in {"record_written", "record_final", "record_error"}:
            return
        key = data.get("document_id"), data.get("version_id")
        if not all(key):
            key = (data.get("source"), data.get("name"))
        if event != "record_error":
            self.put(self.written_view, self.written, key, data, append=event == "record_written")
            self.refresh_count()
        status = data.get("status")
        stage = data.get("stage") or "Đọc / chuyển đổi"
        error_key = (*key, stage)
        if event == "record_error" or status in ERROR_STATES or "OCR failed" in (data.get("detail") or ""):
            reason = data.get("detail") or status
            self.put(self.error_view, self.errors, error_key, {**data, "stage": stage, "detail": reason})
        elif event == "record_final":
            self.errors.remove(error_key)
        self.error_title.setText(f"Tệp gặp lỗi · {self.errors.rowCount():,} mục")


    def refresh_count(self):
        total = self.saved_before_start + self.written.rowCount()
        self.written_title.setText(f"Bản ghi đã ghi · {total:,}")
