# M4.3 专业图层系统报告 (`M4_3_LAYER_ENGINE_REPORT.md`)

## 一、图层与合成能力 ([creator.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_core/creator.py), [paint_engine.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_core/paint_engine.py), [layer_panel.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_client/ui/layer_panel.py))

1. **图层功能**：每个 `PaintLayer` 独立持有 RGBA 像素缓冲（保留 Alpha 透明通道），支持可见性、0–100% 独立透明度、重命名、新建、复制、删除、上下与拖拽排序、分组、锁定、锁定透明像素及独立 Undo/Redo。
2. **混合模式与递归分组**：实现 `normal`、`multiply`、`screen`、`overlay` 四种像素级混合模式及分组递归合成。
3. **9 层专业预置模板** (`TextureDocument.with_default_templates()`)：`Skin Base`、`Skin Details`、`Eyebrows`、`Eyelashes`、`Eyeliner`、`Eyeshadow`、`Lips`、`Freckles`、`Makeup`，眉毛与睫毛完全独立，不污染底图。
