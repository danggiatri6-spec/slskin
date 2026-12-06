# SLSkin M6.1 Final Acceptance Report (`M6_1_FINAL_ACCEPTANCE_REPORT.md`)

**Branch:** `feat/m6-1-live-provider-validation`  
**Ruff Lint:** `All checks passed!` (0 errors)  
**Desktop Smoke Test:** `python -m slskin_client.main --smoke-test` -> exit code `0`  
**Pytest Suite:** `70 passed, 1 skipped, 1 warning in 44.33s`

---

## 1. 已通过的真实 API 测试
- **无**（当前环境中未配置外部 API 密钥，`SLSKIN_LIVE_AI_TEST` 与 `SLSKIN_OPENAI_API_KEY` 均未设置）。

## 2. 仅通过 Mock / Offline 的测试（70 passed）
- **OFFLINE 本地功能**（无 Key 正常运行）：
  - `LLMIntentRouter` 规则回退、多轮上下文继承与 `preserve_features` 累积。
  - `AIProvider` 缺失密钥/401/429/5xx 错误分类与重试。
  - `MorphEngine` + `validate_morph_deformation` 顶点位置、法线重算、翻转三角面检测、边长比、Undo/Redo。
- **MOCK HTTP / 后端测试**（`httpx.MockTransport` & `MockInpaintingBackend`）：
  - `OpenAIChatLLMProvider` & `OpenAIImageEditProvider` 官方接口参数兼容测试（`gpt-image-1` 省略 `response_format`、尺寸归一化、透明 Alpha Mask 反转）。
  - 3 类局部重绘场景（眼下细纹+保留毛孔、局部痘印淡化、局部妆容调整）严格满足 `protected_max_diff == 0.0`、`non_editable_max_diff == 0.0` 与独立 `PaintLayer` 输出。
  - 桌面端 E2E 完整操作链（导入皮肤 -> 测试连接 -> 选区 -> 生成 -> 前后对比 -> 接受 -> 撤销 -> 重新生成 -> 历史与成本更新）。

## 3. 尚未验证的项目
- 真实 OpenAI `gpt-4o-mini` / `gpt-image-1` 在真实人像皮肤贴图上的生成视觉质量与真实 Token/图像账单扣费。
- 真实商业 Second Life Bento 头部 `.dae` 模型上的 AI Morph 形变实测。

## 4. 被外部条件阻塞的项目（BLOCKED）
- `LIVE_PROVIDER_TEST=BLOCKED`（`test_m6_1_live_openai_chat_and_image_edit` SKIPPED）：阻塞原因 — 未提供外部 `SLSKIN_OPENAI_API_KEY` 与 `SLSKIN_LIVE_AI_TEST=1`。
- 官方 Second Life Bento 头部网格实测与 SL Viewer 上传验证：阻塞原因 — 仓库未包含第三方商业 SL Bento `.dae` 模型且无本地 SL Viewer / Beta Grid 连接。
