# slskin

面向 Second Life (SL) 的 AI 皮肤与角色外观创作平台（本地客户端 + 云端 AI 服务）。

## 架构概览

- `src/slskin_core`: 统一资产数据结构 (`SkinAsset`, `MeshAsset`, `MorphAsset`, `MaterialAsset`, `AppearanceState`, `EditOperation`)、版本历史 DAG 与本地/云端通信契约。
- `src/slskin_client`: 基于 Python 3.12 + PySide6 + ModernGL 的本地桌面客户端（实时 3D 预览、自然语言重绘交互、SL 资产导出）。
- `src/slskin_cloud`: 基于 FastAPI 的云端 AI 服务（HTTP/WebSocket API + 可插拔 AI 模型后端 + AI Appearance Engine 意图路由）。

## 快速开始（Python 3.12）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\pytest.exe
```

启动云端服务：
```powershell
.\.venv\Scripts\uvicorn.exe slskin_cloud.app:app --reload
```

启动本地客户端：
```powershell
.\.venv\Scripts\python.exe -m slskin_client.main
```
