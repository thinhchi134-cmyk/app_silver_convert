STYLE = """
QMainWindow, QWidget#workspace { background: #eef4fc; }
QWidget { color: #152746; font-family: "Segoe UI"; font-size: 13px; }
QFrame#sidebar { background: #0d203a; }
QLabel#title { color: #ffffff; font-size: 23px; font-weight: 700; }
QLabel#subtitle { color: #b9cce5; }
QPushButton#step {
    min-height: 40px; text-align: left; padding-left: 12px;
    background: transparent; border: 1px solid transparent; color: #dbe8fb;
}
QPushButton#step:hover { background: #1b3557; }
QPushButton#step:checked { background: #1556b1; border-color: #3479db; color: white; font-weight: 700; }
QPushButton#step:focus { border-color: #7cb4ff; }
QFrame#card { background: #ffffff; border: 1px solid #d4e2f4; border-radius: 12px; }
QLabel#section { color: #102345; font-size: 23px; font-weight: 700; }
QFrame#sourcePanel { background: #f8fbff; border: 1px solid #d4e2f4; border-radius: 9px; }
QRadioButton#sourceChoice {
    min-height: 58px; padding: 0 12px; spacing: 9px; font-weight: 600;
    background: #f3f7fe; border: 1px solid #cdddf2; border-radius: 8px;
}
QRadioButton#sourceChoice:hover, QRadioButton#sourceChoice:focus { border-color: #739fe0; }
QRadioButton#sourceChoice:checked { background: #e7f1ff; border-color: #1769e0; color: #123e80; }
QFrame#sourceInfo { background: #f1f6ff; border: 1px solid #d4e2f4; border-radius: 8px; }
QLabel#sourceInfoTitle { font-size: 15px; font-weight: 700; }
QLabel#sourceNotice { background: #eaf2ff; border-radius: 6px; padding: 10px; }
QLabel#sourceNotice[tone="success"] { background: #def5e8; color: #15633f; }
QLabel#sourceNotice[tone="error"] { background: #fff0f2; color: #962b37; }
QWidget#jobProgress { background: #f1f6ff; border: 1px solid #d4e2f4; border-radius: 8px; }
QLabel#status, QLabel#progressCount { color: #174d9c; font-weight: 700; }
QLineEdit, QComboBox, QPushButton {
    min-height: 32px; border: 1px solid #c7d7eb; border-radius: 6px;
    padding: 0 10px; background: white;
}
QPushButton:hover { background: #edf5ff; }
QLineEdit:focus, QComboBox:focus, QPushButton:focus { border-color: #1769d8; }
QPushButton#run { background: #115ed0; border-color: #115ed0; color: white; font-weight: 700; }
QPushButton#run:hover { background: #0d50b3; }
QPushButton#run:focus { border-color: #082d6b; }
QPushButton#abort:enabled { color: #a22532; border-color: #e5b6be; }
QPushButton#abort:hover { background: #fff0f2; }
QPushButton:disabled, QPushButton#run:disabled { background: #edf2f8; color: #64758c; border-color: #d7e2f1; }
QTableView {
    background: white; alternate-background-color: #f4f8ff; gridline-color: #e0e9f5;
    border: 1px solid #d4e2f4; selection-background-color: #dceaff; selection-color: #102345;
}
QHeaderView::section { background: #eaf2ff; border: none; padding: 7px; font-weight: 600; }
QTabWidget::pane { border: 1px solid #d4e2f4; }
QTabBar::tab { background: #eef4fc; padding: 7px 12px; }
QTabBar::tab:selected { background: #dceaff; color: #154c9c; }
QPlainTextEdit { background: #0e223c; color: #dce9fb; border-radius: 7px; padding: 9px; font-family: Consolas; }
QProgressBar { background: #dbe7fa; border: none; border-radius: 4px; max-height: 8px; }
QProgressBar::chunk { background: #1769e0; border-radius: 4px; }
"""
