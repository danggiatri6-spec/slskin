# M4.2 UV Profile 校准报告 (`M4_2_UV_CALIBRATION_REPORT.md`)

## 一、实现内容

1. **UVRegion 校准状态与多边形支持** ([uv_regions.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_core/uv_regions.py))
   - 每个语义区域（`forehead`、`left_eye_area`、`right_eye_area`、`nose_bridge`、`nose_ala_left`、`nose_ala_right`、`left_cheek`、`right_cheek`、`upper_lip`、`lower_lip`、`chin`、`neck`）默认状态为 **`UNVERIFIED`**。
   - 支持通过 `set_region_polygon()` 对左右对称区域分别进行多边形校准（校准后标记为 `CALIBRATED`），支持 `detect_region_overlaps()` 区域重叠检测，以及 `save_profile` / `load_profile` 持久化与不同 Mesh Profile 严格隔离。

2. **Creator UV 校准工作面板** ([uv_calibration_panel.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_client/ui/uv_calibration_panel.py))
   - 在 Creator 右侧检查器新增 **`UV 校准`** 标签页，集成：
     - `.dae` / `.obj` 导入按钮与网格状态提示（未导入真实网格时明确提示“程序化测试网格 - 非真实 SL 头部”）。
     - UV Wireframe 画布与交互式 4 点多边形区域标注。
     - 12 个区域 `UNVERIFIED` / `CALIBRATED` 状态列表、重叠检测提示及 Profile 保存/加载。
