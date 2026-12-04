from PySide6.QtWidgets import QFormLayout, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout


class Page(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setObjectName("card")
        self.content = QVBoxLayout(self)
        self.content.setContentsMargins(16, 12, 16, 12)
        self.content.setSpacing(8)
        heading = QLabel(title)
        heading.setObjectName("section")
        self.content.addWidget(heading)

    def form(self):
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.content.addLayout(form)
        return form

    def actions(self, *, left=(), right=()):
        row = QHBoxLayout()
        for position, group in enumerate((left, right)):
            if position == 1:
                row.addStretch()
            for title, callback in group:
                button = QPushButton(title)
                button.clicked.connect(callback)
                row.addWidget(button)
        self.content.addLayout(row)
