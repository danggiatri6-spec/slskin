# M4.4 毛发笔刷质量报告 (`M4_4_BRUSH_QUALITY_REPORT.md`)

## 一、质量改进 ([brush_engine.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_core/brush_engine.py))

1. **曲线平滑与根尖锥度**：`_draw_hair_strand` 将二次贝塞尔步长加密至 `0.75px`（每根至少 12 步），从 `root_width_px` 平滑衰减至 `tip_width_px`，并在根部自然衔接皮肤、尖端柔和收尾。
2. **自然差异化**：每根毛发独立施加长度（±12%）、角度（±10°）与颜色抖动，避免机械重复排列。
3. **左右独立控制与实时预览**：支持 `hair.side`（`left` / `right` / `both`）与 `mirror_x` 对称；新增 `render_brush_preview` 在 UI 中实时预览笔刷/毛发效果。
4. **UV 接缝与拉伸补偿**：`_blend_pixel_dab(..., wrap_x=True)` 使跨 `u=0/1` 接缝的眉毛、上下睫毛与发丝连续包裹不断裂；`stretch_comp` 对各向异性 `uv_scale` 做宽度补偿。

> 边界声明：以上质量与接缝验证基于程序化测试网格与测试 UV 贴图完成，尚未在真实 SL 头部 `.dae`/`.obj` 网格上验证解剖定位。
