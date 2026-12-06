# Photo2Skin 外部能力融合记录

## 本次融合目标

将可选的真实人脸关键点检测接入现有 Photo2Skin 管线，不替换 SL 原生 UV、纹理图层、三域资产或导出系统。

## 已有能力（复用，不重写）

- `Photo2SkinPipeline`：照片处理总管线。
- `photo_alignment.py`：SL Head UV 解剖锚点与 TPS/仿射映射。
- `uv_projection.py`：UV 投射与区域置信度。
- `color_matcher.py`、`multi_view_fusion.py`、`seam_repair.py`：肤色匹配、多视角融合和接缝修复。
- `Photo2SkinWorkspace`：Head/Upper/Lower 工作区、图层交接、3D 预览和三域导出。

## 本次新增

- 可选 `MediaPipeLandmarkDetector`，使用 FaceMesh 的稳定解剖索引提供双眼、鼻尖、嘴角和下巴锚点。
- `create_landmark_detector()` 工厂：优先使用 MediaPipe；未安装或当前构建不支持时明确回退到现有启发式检测器。
- `photo_ml` 可选依赖组，不把重量级 ML 依赖强制加入基础安装和 Windows 包体。

## 安装真实人脸关键点后端

```bash
pip install -e ".[photo_ml]"
```

## 重要边界

1. MediaPipe 只负责照片空间的人脸关键点，不负责 SL UV 映射。
2. 现有 `photo_alignment.py` 的 SL UV 对应关系仍是唯一投射目标，不能用普通人脸 UV 替代。
3. Upper/Lower 不应把脸部照片投射逻辑硬套上去；应使用各自身体区域分割、姿态/视角与 SL 身体 UV 对应表。
4. 当前默认 SL 头部 UV 锚点仍需用真实 SL 头部网格和实测纹理做视觉验收；通过单元测试不代表贴图已达到真实头像质量。
5. 后续优先项：交互式 landmark 校正、皮肤区域语义分割、基于网格 UV 的可见性遮罩、照片光照去除、局部五官独立图层，以及真实样本回归测试。

## 验收要求

- 无 MediaPipe 环境下仍可启动，行为与原启发式后端兼容。
- 安装 MediaPipe 后，检测结果标记 `mediapipe-facemesh-468`。
- 未检测到人脸时返回失败，不伪造关键点。
- 头部照片生成结果必须保留基础模板与未覆盖区域；不得用空白结果覆盖 Upper/Lower。


## 第二阶段：五官独立 UV 图层

- 新增 `feature_extraction.py`：从眼睛、鼻尖、嘴角、下巴锚点构建左右眼、眉区、鼻区、唇区独立软遮罩。
- 每个遮罩复用现有 SL Head TPS 对应关系投射到同一 UV，不创建另一套 UV 坐标系。
- `Photo2SkinResult.feature_masks_uv` 返回独立 UV 遮罩。
- Photo2Skin 工作区将完整照片结果保留为基础图层，并额外创建左右眼、眉毛、鼻子、嘴唇可编辑图层。
- 该阶段采用锚点椭圆区域作为跨照片的稳定初版；后续应以 FaceMesh 多点轮廓替换，特别是眼睑、眉弓和唇缘，以提升边界精度。
- 测试覆盖遮罩独立性、非空性、尺寸和 UV 投射输出。


## MediaPipe Tasks runtime

- Optional extra: `pip install -e ".[photo_ml]"` (MediaPipe 1.2.3).
- Uses the current MediaPipe Tasks FaceLandmarker API rather than the removed legacy `solutions.face_mesh` API.
- The official `face_landmarker.task` model is downloaded on first ML inference and cached at `~/.cache/slskin/models`.
- Set `SLSKIN_FACE_LANDMARKER_MODEL` to use a pre-downloaded model file or an offline deployment asset.
- If the package, model download, or inference is unavailable, the per-photo detector falls back to the heuristic landmark backend.
- Semantic eye, brow, nose, and lip contours are transformed through the same distortion correction and TPS mapping as the source photo.
