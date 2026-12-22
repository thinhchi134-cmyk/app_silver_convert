import os
from pathlib import Path
import sys

from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow


def main():
    node = Path(__file__).resolve().parent / "runtime" / "node"
    if (node / "node.exe").is_file():
        os.environ["PATH"] = str(node) + os.pathsep + os.environ.get("PATH", "")
        os.environ["SILVER_BUNDLED_RUNTIME"] = "1"
        os.environ["PYTHONNOUSERSITE"] = "1"
        os.environ.pop("PYTHONHOME", None)
        os.environ.pop("PYTHONPATH", None)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    if "--images" in sys.argv:
        window.show_page(window.pages.indexOf(window.image_page))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
