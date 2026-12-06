"""Smoke test for PySide6 + ModernGL local client startup."""

from slskin_client.main import main


def test_client_smoke_startup() -> None:
    exit_code = main(["--smoke-test"])
    assert exit_code == 0
