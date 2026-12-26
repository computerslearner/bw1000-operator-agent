# HIP-Forge v7 实证归档

本目录是 HIP-Forge v7 主线结果的仓库内证据包。

## 身份

- 来源目录 `results/hip_v7_core_slots_20261226/`
- 主线合并提交 `b016b35`
- 当前主线 HEAD 由 `summary.json` 的 `main_head_at_import` 记录
- 归档状态为开发证据
- `formal_performance_eligible=false`

## 内容

原始 24 组运行目录保持原结构，每组包含 `campaign_plan.json`、`trajectory.json`、`audit.json` 和 `device-selection.json`。其中包括：

- Qwen3.8 prior 10 组
- gpt-6.2-sol prior 10 组
- Qwen3.8 single 2 组
- gpt-6.2-sol single 2 组

`summary.json` 提供逐运行摘要、设备选择、成本账本和限制说明。`manifest.sha256` 提供本证据包文件摘要。

## 证据边界

本包支持审阅 v7 的运行身份、审计结果、模型请求账本、槽位晋升统计和 Holdout 路由。它不包含 hsaco、原始 CSV 计时窗口或完整 BW1000 环境，因此不能替代正式多窗口冻结验收。仓库中的 `configs/paired_agent_freeze_v1.json` 是先前登记的三任务四臂配对研究冻结协议，当前状态仍是 `protocol_frozen_pending_execution`。v7 双模型 24 组结果尚未登记独立的正式冻结协议。

设计和结果解释见 [HIP-Forge v7 第 15 节](../../../docs/BW1000多形状HIP源码Agent优化系统设计方案.md#15-hip-forge-v7全-1010-算子核心计算访存-slot分层动作门控抖动保护与双模型完备实证-2026-12-26-2424-pass)。
