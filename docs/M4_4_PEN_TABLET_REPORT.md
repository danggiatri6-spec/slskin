# M4.4 数位板与笔刷交互报告 (`M4_4_PEN_TABLET_REPORT.md`)

## 压感与交互实现 ([texture_editor.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_client/ui/texture_editor.py), [creator_workspace.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_client/ui/creator_workspace.py))

1. **数位板压感 (`QTabletEvent`)**：`_TextureCanvas.tabletEvent` 读取 `event.pressure()`（归一化至 `[0.05, 1.0]`）并驱动 `BrushEngine` 的大小与透明度动态缩放。
2. **鼠标自动回退**：未检测到数位板事件时，鼠标绘画自动以 `pressure = 1.0` 工作。
3. **快捷键**：`B`（画笔）、`E`（橡皮擦）、`I`（取色器）、`[` / `]`（笔刷尺寸增减）、`Ctrl+Z`（撤销）、`Ctrl+Y`（重做）。
