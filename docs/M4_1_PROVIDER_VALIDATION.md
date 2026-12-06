# M4.1 真实供应商验证报告 (`M4_1_PROVIDER_VALIDATION.md`)

## 验证状态：**BLOCKED（等待供应商信息与安全凭据）**

在当前环境中检查以下环境变量均为 `UNSET`：
- `SLSKIN_AI_API_KEY`: `UNSET`
- `SLSKIN_AI_API_URL`: `UNSET`
- `SLSKIN_AI_PROVIDER`: `UNSET`

按 M4.1 规范：
1. **未执行伪造验证**：未用 `MockTransport` 或 `MockInpaintingBackend` 替代真实远程 AI 验证，也未虚构任何供应商 API 地址或模型名称。
2. **已隔离契约**：已通过 [provider_adapter.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_cloud/engine/provider_adapter.py) 完成 `ProviderAdapter` 抽象接口与异步轮询/超时/尺寸校验基础设施。

---

## 解除 BLOCKED 所需用户输入

请提供以下信息（**API Key 请仅通过本地环境变量注入，勿写入代码或聊天记录中的持久化文件**）：
1. **目标 AI 供应商与官方文档链接**（如 OpenAI Images Edit / Replicate / fal.ai / 自建 ComfyUI/Diffusers 网关）。
2. **官方 API Endpoint URL**（设置于 `SLSKIN_AI_API_URL`）。
3. **官方模型名称 / Version ID**。
4. **认证环境变量名**（默认 `SLSKIN_AI_API_KEY`）。

收到后即可实现对应的 `ProviderAdapter` 子类并执行 Phase 3 真实 SL 头部贴图局部重绘实测。
