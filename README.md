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


## Photo2Skin MVP（当前可用范围）

当前 MVP 优先打通本地桌面端的「SL 底图 → 照片投射 → 预览 → PNG/TGA 导出」闭环：

1. 启动客户端后进入 Photo2Skin 工作区。
2. 选择目标域：Head、Upper Body 或 Lower Body。
3. 点击「导入当前域 SL 底图」，载入已有的 Second Life UV 皮肤底图（PNG/TGA/JPG）。底图会缩放到当前贴图分辨率。
4. 选择照片视角并导入正面照片；Head 正面照建议无遮挡、正脸、光线均匀。
5. 当前自动照片投射 MVP 仅支持 Head 正面照；点击「生成 UV 皮肤贴图」，在预览中检查结果。Upper/Lower 当前支持底图导入与贴图导出，不会错误地套用 Head UV 面罩。
6. 点击「导出合成贴图」，保存当前域 PNG/TGA；也可导出 Head/Upper/Lower 三张贴图。

### UV 与网格规则

- 官方 Second Life .llm Female/Male 网格使用其原生 SL UV；标准官方网格可直接走标准 UV 投射，不要求手工做网格锚点校准。
- 自定义导入的 Head 网格仍必须先完成该网格自己的六个核心锚点校准，不能把官方 SL UV 坐标错误套到其他头模。
- 缺少用户底图时，程序使用开发用占位底色/测试纹理，不是 Linden Lab 官方皮肤模板；正式制作请先导入目标 SL UV 底图。
- 简化代理模型只用于开发预览，不作为 SL UV 或最终验收依据。

### MVP 已知限制

- 当前 Photo2Skin 的主要验证路径是单张正面照片；侧面、多视角融合仍属实验功能。
- 自动五官检测和皮肤分割依赖可用的 MediaPipe Tasks 模型；不可用时会退回启发式检测，质量可能明显下降。
- 上半身/下半身照片自动投射尚未开放；当前仅支持导入已有 SL 底图并导出，不宣称达到生产级身体纹理贴合。
- 导出贴图不等于完成 SL 上传或 Viewer 内验收；请在 Second Life 测试头像上检查接缝、比例和色差。

### 开发与验收

    .\\.venv\\Scripts\\python.exe -m ruff check src tests
    .\\.venv\\Scripts\\pytest.exe
