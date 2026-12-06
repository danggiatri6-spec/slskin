# M4.2 AI Provider Readiness 报告 (`M4_2_PROVIDER_READINESS.md`)

## 一、供应商配置注册机制

新增 [provider_registry.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/slskin/src/slskin_cloud/engine/provider_registry.py) 与 `GET /v1/providers` 接口：

- **`ProviderConfig`** 显式定义外部真实供应商契约字段：
  - `provider_id`
  - `official_docs_url`
  - `model_id`
  - `auth_type` & `auth_env_var`（凭据仅从环境变量读取）
  - `input_image_format` / `mask_format`
  - `supports_async`
  - `response_parser_id`
- **未配置状态处理**：当未注册任何官方供应商时，`ProviderRegistry.get_active_provider()` 抛出 `ProviderNotConfiguredError`，`GET /v1/providers` 返回 `status: "PROVIDER_NOT_CONFIGURED"`，绝不虚构官方 API 或模型名称。
