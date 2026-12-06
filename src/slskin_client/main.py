"""Entry point for the slskin local desktop client."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from slskin_client.ui.main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="slskin Local Desktop Client")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Initialize Qt window and OpenGL/ModernGL viewport, then exit cleanly.",
    )
    args = parser.parse_args(argv)

    app = QApplication(sys.argv[:1])
    window = MainWindow()
    window.show()
    app.processEvents()

    if args.smoke_test:
        window.close()
        app.processEvents()
        return 0

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
