# M4.1 代码审计报告 (`M4_1_AUDIT_REPORT.md`)

> 审计范围：`RemoteInpaintingBackend`、`ProviderAdapter`、Creator 模型选择列表、`UVRegionProfile` (`sl_standard_v1` / `sl_bento_alt_v1`) 与现有测试集。

---

## 一、`RemoteInpaintingBackend` 审计结论

1. **HTTP 请求结构**
   - 现状：原实现直接向 `SLSKIN_AI_API_URL` 发送自定义字段（`source_image_b64`、`editable_mask_b64`、`protection_mask_b64`、`model`、`prompt`、`strength`）。这些字段并非任何真实外部供应商的官方 Schema。
   - M4.1 改进：新增 [provider_adapter.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_cloud/engine/provider_adapter.py)，定义 `ProviderAdapter` 抽象契约与 `GenericJSONProviderAdapter`，将请求头、提交载荷与响应解析与核心管线隔离。在未指定具体官方供应商前，禁止猜测真实供应商 URL 或字段名。
2. **API URL、认证、超时与错误处理**
   - 凭据仅从环境变量 `SLSKIN_AI_API_KEY` 与 `SLSKIN_AI_API_URL` 读取，当前环境中二者均为 `UNSET`。
   - 单次 HTTP 超时默认 `60.0s`；对 HTTP 非 2xx 抛出 `httpx.HTTPStatusError`，对损坏/非法 base64 图像抛出 `ValueError`。
3. **异步任务、轮询与任务超时**
   - 原实现仅支持同步单次 POST。
   - M4.1 改进：`RemoteInpaintingBackend` 已增加 `poll_url` 异步任务轮询循环、`poll_interval` 与总任务超时 `task_timeout`（超时抛出 `TimeoutError`）。
4. **模型名称与真实供应商对应关系**
   - `ai_panel.py` 中的 `["default", "sdxl-inpaint", "flux-fill"]` 为通用占位名称，**尚未绑定具体供应商的官方模型 ID**。
5. **输入、Mask 与输出尺寸/格式处理**
   - 输入图像按 `RGBA` 解码，Mask 按 `L` 解码并缩放到源图尺寸。
   - M4.1 改进：新增 `reject_size_mismatch` 选项与 `size_mismatch_detected` 元数据标记，防止远程返回异常尺寸图像时被静默忽略。
6. **`MockTransport` 误判风险**
   - 原 `test_m4_real_inpaint.py` 中使用 `httpx.MockTransport` 时仍返回 `is_mock_test_result: False`，容易被误读为真实外部 API 调用。
   - M4.1 改进：元数据新增 `"transport_mode": "custom_test_transport"` vs `"live_http"`，严格区分测试传输与真实网络调用。

---

## 二、SL UV 语义区域与真实网格审计结论

核查 [uv_regions.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_core/uv_regions.py) 与 [test_assets.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_core/test_assets.py)：

1. **当前测试网格性质**：`generate_test_avatar_mesh()` 为 `24×32` 程序化 UV 球体，**并非** Second Life 官方 System Head / Bento Head 网格。
2. **12 个语义区域坐标**：`sl_standard_v1` 与 `sl_bento_alt_v1` 的坐标目前与 `generate_test_uv_texture()` 的五官参考线大致对齐，但**尚未针对真实 SL System Head / Lelutka / Catwa 等 Bento 头部 UV 模板做像素级标定**。
3. **TODO 标记**：已在 `get_default_uv_profile` 中显式标记 `TODO(M4.1-UV-AUDIT)`，后续导入真实 SL 头部 UV 模板与 `.dae`/`.obj` 网格后逐一校准 12 个区域坐标与接缝羽化。
