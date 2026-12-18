# 智能插件注意力调配

按当前用户问题和管理员配置的工具权重，为 Agent 注入推理策略与表达策略；工具调用后还可添加检查点，让模型重新衡量本轮拿到的信息。

## 工作方式

1. 在 AstrBot 的 `on_llm_request` 钩子中读取当前 `ProviderRequest` 和可用工具。
2. 依据工具权重、工具说明与用户问题的词面相关度排序工具，并把排序作为本轮软优先级写入系统提示词。
3. 注入可配置的推理规则与表达规则，要求模型优先处理相关资料、忽略低相关内容，避免模板化表达。
4. 可选地加入 `attention_rethink_checkpoint` 内部工具。模型收到工具结果后调用它，插件会根据已调用工具及其优先级返回一段新的注意力指引。

本插件不读取或要求输出完整思维链，也不直接修改 DeepSeek 服务端的 Attention 矩阵。它通过官方 API 请求上下文和 Agent 工具调用回合来引导后续推理。默认只对模型名、Provider 类型或 API Base URL 可识别为 DeepSeek 的请求生效；使用 OpenAI 兼容 Provider 接入官方 API 时，建议将模型名设为 `deepseek-chat`、`deepseek-reasoner` 等可识别值，或配置官方 API Base URL。

## 配置

- `enabled`：总开关。
- `deepseek_only`：默认开启，只处理可识别的 DeepSeek 请求。
- `checkpoint_enabled`：是否增加工具结果后的推理检查点。检查点由模型通过一次 Agent 工具调用触发，会额外占用一轮 DeepSeek API 请求和一次工具调用额度；不需要额外的 API Key。
- `default_tool_weight`：未单独配置工具的默认权重，范围 0–1。
- `max_checkpoint_calls`：限制一轮对话内的检查点调用次数。
- `reasoning_policy`：控制信息筛选、冲突处理和插件输出的可信边界。
- `style_policy`：控制最终表达风格。
- `tool_profiles_json`：按工具精确名称设置权重、关键词和启用状态。

权重示例：

```json
{
  "web_search_tavily": {
    "weight": 0.9,
    "keywords": ["新闻", "联网", "最近发生"],
    "enabled": true
  },
  "old_memory_lookup": {
    "weight": 0.25,
    "keywords": ["以前", "上次", "记得"],
    "enabled": true
  },
  "optional_tool": {
    "weight": 0.0,
    "enabled": false
  }
}
```

低权重只会降低优先级，不会自动禁用工具；只有显式设置 `enabled: false` 才会从本轮候选工具中移除。这样避免插件在用户真正需要某项能力时因启发式匹配错误而误删工具。

## DeepSeek 使用说明

插件复用 AstrBot 中已经配置好的 Provider 和官方 API 调用链，不直接保存 API Key，也不另行创建模型客户端。设置好 DeepSeek Provider 后，插件会在 API 请求前注入策略。DeepSeek 是否遵循这些软优先级仍取决于模型本身；工具权限、AstrBot 的确认流程和平台安全策略不会被插件覆盖。

## 已知范围

- 当前权重匹配使用轻量词面匹配，不会额外调用模型做分类，也没有引入 embedding 依赖。
- `attention_rethink_checkpoint` 在 Agent 提示模型调用后才会执行；如模型忽略该指引，首轮注入的策略仍然有效。
- 第三方 Agent Runner（如 Dify、Coze）可能不经过 AstrBot 的本地工具循环，因此不会获得同样的结果后检查点；初始请求策略仍由对应 Runner 的 LLM 请求钩子处理。
- 多模态选择使用工具描述和用户消息中的文本线索；插件不会读取模型内部多模态 Attention 分布。
