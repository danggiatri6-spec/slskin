# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for packaging the SLSkin Windows Release Candidate."""

from PyInstaller.utils.hooks import collect_all

mp_datas, mp_binaries, mp_hiddenimports = collect_all("mediapipe")
block_cipher = None

a = Analysis(
    ["../src/slskin_client/main.py"],
    pathex=["../src"],
    binaries=mp_binaries,
    datas=[
        ("../src/slskin_core/sl_native_assets", "slskin_core/sl_native_assets"),
        ("assets/face_landmarker.task", "models"),
        *mp_datas,
    ],
    hiddenimports=[
        "moderngl",
        "glcontext",
        "PySide6.QtOpenGLWidgets",
        "slskin_core",
        "slskin_cloud",
        "slskin_cloud.engine.providers",
        "slskin_cloud.engine.llm_router",
        "slskin_cloud.engine.inpaint",
        "httpx",
        "pydantic",
        "PIL",
        "numpy",
        "mediapipe",
        "mediapipe.tasks.python",
        "mediapipe.tasks.python.vision",
        *mp_hiddenimports,
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "ruff", "uvicorn"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="slskin-studio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="slskin-studio",
)
