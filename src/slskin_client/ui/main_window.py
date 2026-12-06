"""Main desktop window hosting Photo2Skin and Creator dual workspaces."""

from __future__ import annotations

from PySide6.QtWidgets import QMainWindow, QTabWidget

from slskin_client.api_client import CloudAPIClient
from slskin_client.session import ProjectSession
from slskin_client.ui.creator_workspace import CreatorWorkspace
from slskin_client.ui.photo2skin_workspace import Photo2SkinWorkspace


class MainWindow(QMainWindow):
    """slskin Dual-Workspace Studio (Photo2Skin + Creator)."""

    def __init__(self, api_client: CloudAPIClient | None = None) -> None:
        super().__init__()
        self.setWindowTitle("slskin Studio — Photo2Skin & Creator")
        self.resize(1280, 780)

        self.session = ProjectSession()
        self._api = api_client or CloudAPIClient()

        self.tabs = QTabWidget(self)
        self.photo2skin_ws = Photo2SkinWorkspace(self.session, self)
        self.creator_ws = CreatorWorkspace(self.session, api_client=self._api, parent=self)

        self.tabs.addTab(self.photo2skin_ws, "1. Photo2Skin")
        self.tabs.addTab(self.creator_ws, "2. Creator")
        self.tabs.currentChanged.connect(self._on_workspace_switched)
        self.photo2skin_ws.open_in_creator_requested.connect(self.open_creator_workspace)

        self.setCentralWidget(self.tabs)

    def open_photo2skin_workspace(self) -> None:
        self.tabs.setCurrentWidget(self.photo2skin_ws)

    def open_creator_workspace(self) -> None:
        self.creator_ws.refresh_from_session()
        self.tabs.setCurrentWidget(self.creator_ws)

    def _on_workspace_switched(self, index: int) -> None:
        if index == 0:
            self.photo2skin_ws.refresh_from_session()
        elif index == 1:
            self.creator_ws.refresh_from_session()
