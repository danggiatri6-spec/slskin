# M4.3 专业笔刷引擎报告 (`M4_3_BRUSH_ENGINE_REPORT.md`)

## 一、Brush Engine 架构 ([brush_engine.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_core/brush_engine.py))

1. **核心模型**：`BrushDefinition` / `BrushPreset`、`BrushDynamics`、`HairStrokeSettings`、`BrushPresetRegistry`、`BrushEngine`。
2. **已实现 19 种预置笔刷**：
   - **眉毛专用（4 种）**：`eyebrow_single_hair`、`eyebrow_hair_flow`、`eyebrow_fill`、`eyebrow_soft_shade`。采用二次贝塞尔曲线渲染单根毛发，实现**根部粗、尖端细**的自然锥度衰减、弯曲度、生长方向、颜色随机抖动与 `mirror_x` 左右对称镜像。
   - **睫毛专用（5 种）**：`eyelash_single`、`eyelash_cluster`、`upper_lash`、`lower_lash`、`lash_volume`，支持上下眼睑弯曲方向、簇密度与左右镜像。
   - **通用皮肤（10 种）**：`basic_brush`、`soft_brush`、`hard_brush`、`hair_strand`、`freckle_stamp`、`mole_stamp`、`pore_texture`、`smudge`、`eraser`、`color_picker`。
3. **2D / 3D 同步与 UV 接缝**：`BrushEngine` 同时服务于 2D UV 与 3D 射线表面绘画，支持 `uv_scale` 尺度补偿及跨 `u=0/1` UV 接缝拆分。
