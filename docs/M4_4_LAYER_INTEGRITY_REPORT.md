# M4.4 图层可靠性报告 (`M4_4_LAYER_INTEGRITY_REPORT.md`)

## 像素级验证结果 ([test_m4_4_qa_and_workflow.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/tests/test_m4_4_qa_and_workflow.py))

1. **50% 透明度保存与重载**：保存为 PNG + JSON 后重新加载，像素级合成结果与保存前完全一致（`200 * 0.5 + 100 * 0.5 = 150`）。
2. **分组透明度不重复计算**：分组内子图层先合成为独立透明缓冲，再乘以分组自身 `opacity`（`200 * 0.5 + 0 * 0.5 = 100`）。
3. **混合模式与隐藏图层**：`normal`、`multiply`、`screen`、`overlay` 像素数学正确；隐藏图层不参与合成。
4. **锁定透明像素 (`lock_alpha`)**：开启后透明像素（`alpha == 0`）拒绝上色。
5. **多图层性能**：25+ 图层（512×512）合成耗时远低于 `2.0s`。
