# 技术依赖与许可证清单

所有核心运行时与开发依赖均在 `pyproject.toml` 中精确锁定版本，并统一绑定 Python 3.12 (`>=3.12,<3.13`)。

| 依赖包 | 锁定版本 | 许可证 | 用途 |
| :--- | :--- | :--- | :--- |
| `pydantic` | `2.10.6` | MIT | 统一资产数据结构与通信契约校验 |
| `numpy` | `2.2.3` | BSD-3-Clause | 3D 顶点/法线/矩阵运算 |
| `pillow` | `11.1.0` | HPND (MIT-like) | SL 1024/2048 贴图读写与处理 |
| `PySide6` | `6.8.2.1` | LGPL-3.0 | Windows 桌面客户端 GUI 与 Qt OpenGL 容器 |
| `moderngl` | `5.12.0` | MIT | 实时 3D 预览渲染引擎 |
| `fastapi` | `0.115.11` | MIT | 云端 HTTP + WebSocket API 服务 |
| `uvicorn` | `0.34.0` | BSD-3-Clause | 云端 ASGI 服务器 |
| `httpx` | `0.28.1` | BSD-3-Clause | 客户端 HTTP 通信与 FastAPI 测试 |
| `websockets` | `15.0` | BSD-3-Clause | WebSocket 任务进度流 |
| `pytest` (dev) | `8.3.5` | MIT | 自动化单元与集成测试 |
| `ruff` (dev) | `0.9.9` | MIT | 代码规范与静态检查 |
| `pyinstaller` (packaging) | `6.12.0` | GPL-2.0-with-PyInstaller-exception | Windows 独立桌面端打包 |
