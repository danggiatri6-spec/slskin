# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for packaging the SLSkin Windows Release Candidate."""

block_cipher = None

a = Analysis(
    ["../src/slskin_client/main.py"],
    pathex=["../src"],
    binaries=[],
    datas=[("../src/slskin_core/sl_native_assets", "slskin_core/sl_native_assets")],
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
