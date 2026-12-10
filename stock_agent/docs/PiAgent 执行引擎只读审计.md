# PiAgent 执行引擎只读审计

2026 年 11 月 26 日 · 个股分析单 Agent 与 Benchmark 评测

**建议采用本地 Python 代理 MCP，保留 Pi 作为 Agent 执行引擎。** Python 代理负责数据源路由、`as_of`、缓存、故障注入和原始回包落盘。Python 批跑程序负责用例、预算、断点和评分。Pi 负责向 DeepSeek 发工具定义、执行模型选择的工具、回送结果并生成回答。现有直连三家 MCP 的 Pi 入口可保留作 Baseline。

审计对象为 `piagent`（`8209929` 提交）、Pi CLI **1.6.0**（`@earendil-works/pi-coding-agent`）、项目 MCP 配置和 11 月 25 日已有实测存档。两套代码分开核对。本次只新增本报告，现有代码与配置保持原样。结论中的“已实测”均来自存档。参考：`piagent/README.md:39` · `@earendil-works/pi-coding-agent/package.json:2`。

| 维度 | 结论 |
| --- | --- |
| 工具拦截与 Mock | 支持模型前的 TS/JS 钩子。Python stdio MCP 代理可在请求和响应两端控制数据，并支持离线回放。 |
| Python 工具和四工具统一 | Python 函数需经 stdio MCP 或 TS/JS 桥接暴露。改造量主要在数据适配和时间口径。 |
| 批量与完整轨迹 | JSON CLI、RPC 可做批跑。用例级断点、上游原文和精确模型载荷需独立落盘。 |
| Prompt、上限和 DeepSeek | Prompt 易替换。CLI 未见工具轮次上限，硬预算需宿主实现。DeepSeek 关思考多轮已跑通，开思考与异常回传仍待验收。 |
| 虚拟机与配置复用 | 发布包部署成本中等。三家 endpoint、鉴权头和 MCP schema 可复用，Wind 数据调用和公司 VM 网络仍待验证。 |

## 1. 工具返回层拦截与 Mock

Pi 在把结果追加进对话上下文前调用扩展的 `tool_result`。它提供 `toolName`、`toolCallId`、`input`、`content`、`details`、`structuredContent` 和 `isError`。处理器可以重写返回。若替换 `content`，同时返回对应的 `structuredContent` 才会保留该字段。模型随后读取工具消息的 `content`。核心 SDK 也提供 `afterToolCall`。（参考：`piagent/packages/coding-agent/src/core/agent-session.ts:718`、`types.ts:1499`、`agent-loop.ts:267,933`）

原生 MCP 工具先经 Pi 转换，钩子的 `content` 可能已经截断。对收到标准 `CallToolResult` 的情况，Pi 同时把完整结果对象放进 `structuredContent`，去掉结果对象顶层的 `_meta`。这仍是已解析的结果对象。若 HTTP 或协议层失败，执行器可能只生成异常文本。扩展本体运行在 Node.js；可以用 JS/TS 调 Python 子进程或本地进程，但结果钩子触发时，上游调用已经发生。若用该钩子改写结果，需在改写前另外保存原值。（参考：`piagent/packages/coding-agent/src/extensions/mcp/tools.ts:84`、`agent-loop.ts:833`、`types.ts:1812`）

**本地代理首选 stdio。** Pi 根据 `command`、`args`、`env`、`cwd` 启动 Python MCP 子进程。标准输出承载协议，诊断可走 stderr 或独立文件。如果生产部署需要跨进程共享服务，也可以接本机或内网的 Streamable HTTP，它支持 `text/event-stream`。旧式独立 SSE 配置 `type: "sse"` 会被拒绝。（参考：`piagent/packages/mcp/src/config.ts:119`、`runtime.ts:103`、`stdio.ts:96`、`streamable-http.ts:310`）

代理在上游调用前按用例锁定 `symbol`、`as_of` 和故障场景，命中缓存或 Mock 时可以直接回包。实查时尽量给上游带截止条件，并在代理再次校验返回记录。行情按评测时点和可用的交易数据切片，公告、新闻与财报按披露或发布时间校验。已有重述的财报还要验证历史版本是否可取。无法核实可用时间的数据需标注并从该时点结果中排除。缓存键纳入数据源、规范化参数、`as_of`、场景和数据版本。超时应区分“返回模拟超时错误”和“真实等待触发截止”，空值和多源冲突各留独立标记，供应商回包与实际交给模型的结果分别保存。

## 2. 本地 Python 工具与四个业务工具

Pi 的 `pi.registerTool()` 和 SDK `customTools` 接收带 schema 和执行函数的 JS/TS 工具定义。当前 API 没有直接接收 Python 函数的入口。Python MCP 可以在同一进程中调用 AkShare、访问三家上游，并向 Pi 发布四个工具。建议四个都设为 `direct`。模型侧通常看到 `mcp__<server>__<tool>` 前缀，评分时把它映射回业务名即可。（参考：`piagent/packages/coding-agent/src/core/extensions/types.ts:598,1717`、`sdk.ts:84`、`naming.ts:13`）

| 业务工具 | 初始接入依据 | 主要改造 |
| --- | --- | --- |
| `get_prices` | 同花顺历史行情工具已跑通，可增加 AkShare 行情 | 统一证券代码、交易日、时区、复权和区间边界，保证日期与收盘价取自同一行。 |
| `get_financials` | 东财发现了 `mx_ashare_finance_data(query)`，可增加 AkShare 财报 | 统一期间、披露日、单位、币种与累计/单季。逐项核验历史版本覆盖和分歧。 |
| `get_news` | 东财发现了 `mx_finance_search_news(query)` | 解析原文链接和发布时间，做去重、截止过滤，标注来源覆盖。 |
| `get_announcements` | 东财 `mx_finance_search_notice(query)` 已跑通 | 统一发布时间、标题和链接。按业务字段过滤和排序，保留完整回包。 |

建议四个工具共用状态、来源、实际取数时间、截止时间、证据和原始回包引用等输出字段。Wind 在本地已有网关定义，等真实下游工具和字段验证后再映射到适用工具。**单源四工具骨架的工程量低到中，四源对齐和 L3 可重复评测的工程量中等偏高。** 主要成本是财报版本、公告准确时间、供应商覆盖、单位转换和冲突策略。这部分工作在 Pi 和 Python 手写循环两条路线中都存在。

## 3. 批量调用与可归因轨迹

**约 450 次评测可从 Python subprocess 加 JSON 模式起步。** 每个用例可独立启动 `pi --mode json --no-session`，逐行读取 stdout，单独存 stderr。现有存档含 741 条 Pi 事件，从用户输入到 `agent_settled`，覆盖 3 次 DeepSeek 请求和 3 个工具动作，含 Pi 本地 `tool_search`。需要复用进程时可选 `--mode rpc`，以 `prompt` 提交、`agent_settled` 收尾，之后 `new_session` 再跑下一案。RPC 响应只表示命令处理完毕，`agent_end` 之后仍可能有重试、压缩或后续工作。JSON 模式要同时检查最终助手消息的 `stopReason` 和 `errorMessage`，源码中的文本模式退出码检查未覆盖 JSON 分支。（参考：`piagent/packages/coding-agent/src/modes/print-mode.ts:127`、`docs/rpc.md:63`、`rpc-mode.ts:409`）

| 需要的字段 | 默认轨迹可取内容 | 要补的证据 |
| --- | --- | --- |
| 工具名与入参 | `tool_execution_start` 给 `toolName`、`toolCallId`、`args`。按 `toolCallId` 配对结束事件。 | 完整记录模型选择的工具、代理实际传给上游的工具和入参。网关内的子调用由代理单独记录。 |
| 结果与错误 | `tool_execution_end` 有 `result`、`isError`、可用时有 `durationMs`。普通 MCP 结果可从 `result.structuredContent` 取未截断的对象。 | 代理另存供应商原文/协议错误、过滤后的模型结果、缓存和 Mock 命中。默认事件包含钩子处理后的结果。 |
| 模型思考与回答 | `message_update` 可有 `thinking_delta`。用最终 `message_end` 中的 thinking 块、助手文本、`usage`、`stopReason` 和错误信息定稿。 | 只记录供应商实际返回且 Pi 暴露的思考文本。此存档三次请求均为 `thinking.disabled`，没有非空 `reasoning_content`，应记为缺省。 |
| 实际模型可见输入 | 工具结果事件和消息事件可复盘多数内容。 | 精确重建请求时可通过 TS/JS `before_provider_request` 保存待发送 payload，或在传输层采集。发送给模型的工具列表也应保留以判定选工具错误。 |

**实际对照。** 东财公告工具的原始文本为 **44,947 字符**，与事件的 `result.structuredContent.content[0].text` 一致。事件的模型向 `result.content[0].text` 为 **10,115 字符**，与下一次 DeepSeek 请求的工具消息逐字一致。两者都要留存，才能判断数据源原本没给、Pi 转换后没给，还是模型拿到证据却误用。（参考：`piagent/packages/coding-agent/docs/json.md:60`、`agent-loop.ts:922`、`sdk.ts:374`）

断点续传由批跑程序按 `case_id + 配置版本 + 数据/场景版本` 管理。每次尝试用独立 `run_id`，流式保存事件，完成后才写终态，失败和中断按策略重跑。轨迹可用 schema 版本与 `tool_call_id`、上游请求 ID、顺序号关联，并区分**选错工具、入参/时间错、数据/工具异常、答案引用或推导错误**。此处采用这四类作为字段设计示例。已有评测标签可直接映射到同一份轨迹。

## 4. Prompt 步数上限与 DeepSeek

- **动态 Prompt。** 独立 CLI 进程用 `--system-prompt <SOP 文本或路径>`，也可追加注入指令。持久 RPC 进程若要每案替换完整 Prompt，可用扩展 `before_agent_start` 返回 `systemPrompt`。推荐将 `user_query` 作为用户输入，`symbol`、`as_of` 同步交给代理按用例约束。CLI 的 Prompt 会经过 Pi 的 Prompt 组装。需要逐字控制时用扩展替换，并以实际请求 payload 验证。（参考：`piagent/packages/coding-agent/src/cli/args.ts:121`、`resource-loader.ts:197`、`system-prompt.ts:128`、`types.ts:1517`）
- **硬上限。** 本地 CLI 参数与设置中未找到最大工具轮次选项。核心 `finishTurn` 可在一批工具完成后返回 `{action: "end"}`。它会直接结束这一低层运行，当时可能还没有最终答案。扩展可在 `tool_call` 阶段拦住超额调用，宿主也可通过 RPC `abort` 与进程截止时间收尾。若模型能在一轮提出多次并发调用，轮次预算和实际调用数预算要分别计算。建议批跑把模型请求次数、业务工具调用数和总耗时分别限制，达到预算写出结束原因。若必须在预算内还有最终回答，应留出一次总结预算，并验证总结轮不启动任何工具。代理可管住上游访问次数；仅靠代理无法限制模型继续发起空转请求。（参考：`piagent/packages/agent/src/types.ts:256`、`agent-loop.ts:268`、`agent-session.ts:951`、`rpc-mode.ts:447`）
- **DeepSeek。** OpenAI Chat Completions 适配器识别 DeepSeek，接收流式 `reasoning_content` 并转成 thinking 块，后续可把该字段重放至 assistant 消息。适用兼容条件下字段缺失会补空字符串。工具执行异常会封装成工具错误结果，经 `tool_call_id` 与模型工具调用闭合。消息转换还会对缺失结果的工具调用补带错误标记的 `No result provided`，需从供应商真实空值中区分。11 月 25 日仅验证 `deepseek-flash` 关闭思考的多轮成功路径。开启思考后的重放、超时、无效参数、并行结果部分失败和重试行为需用目标模型及端点独立验收。评测需固定自动重试和上下文压缩策略，因为两者会改变请求次数和模型看到的证据。（参考：`piagent/packages/ai/src/api/openai-completions.ts:580,1334,1415`、`transform-messages.ts:179`、`docs/settings.md:128`）

## 5. 运行依赖 VM 迁移与现有 MCP 复用

Pi CLI 入口对应 npm 包 `@earendil-works/pi-coding-agent@1.6.0`。发布包要求 **Node.js ≥ 22.19.0**。核心是同版本的 `pi-agent-core`、`pi-ai`、`pi-mcp`，CLI 包还带 `pi-tui`、`pi-codemode`，以及 `undici`、`typebox`、`jiti`、`quickjs-wasi` 等依赖。使用已构建包做无终端 UI 的 JSON/RPC 批跑，不需要编译 monorepo 或在 VM 部署模型。代理另建 Python 虚拟环境，固定 MCP 客户端/服务端 SDK 与 AkShare 版本。（参考：`piagent/README.md:39`、`packages/coding-agent/docs/mcp.md:60`）

迁移工程量评为**中等**。优先锁定 Node 和 Pi 发布包，使用目标环境允许的 npm/Python 分发途径，确认 VM 目标操作系统、可用证书链和出网策略。模型和三家 MCP 均依赖远端访问，换 VM 后需核验服务权限与响应。JSONL、原始回包缓存和评分结果需要可写目录。评测配置应与直连 Baseline 隔离。Pi 同时读取 agent 目录与受信任项目的 `.pi/mcp.json`，因此仅设置 `PI_CODING_AGENT_DIR` 或限制模型可见工具不足以隔离项目直连配置。旧日志中 Wind 在未执行取数时仍完成了握手和工具发现。（参考：`piagent/packages/coding-agent/src/config.ts:609`、`extensions/mcp/config.ts:137`）

| MCP | 当前连接和鉴权 | 暴露方式及证据 |
| --- | --- | --- |
| 同花顺 `hithink-finance-a-share` | Streamable HTTP `https://fuyao.aicubes.cn/mcp/a-share`，`X-api-key` | 服务默认 `hidden`，单独把 `get_a_share_prices_historical` 设为 `direct`。发现 21 个工具，行情调用通过。 |
| 东方财富 `mx-ds-mcp` | Streamable HTTP `https://mxapi.eastmoney.com/mxds/mcp`，`em_api_key` | `deferred`，Pi 先发现，模型使用本地 `tool_search` 加载定义后再调用。发现 12 个工具，公告调用通过。 |
| Wind `wind-alice` | Streamable HTTP `https://mcp.wind.com.cn/vserver_wind_tools/mcp/`，`Authorization: Bearer …`，另有 `User-Agent` | `direct`。SSE 响应返回 `market_search_tools(question, topK)` 和 `market_call_tool(toolName, arguments)`。已完成握手和工具发现，业务取数与覆盖待验证。 |

三者当前配置指向厂商 HTTPS 域名。工具定义由服务端 `tools/list` 下发，并非手写在配置中。Python MCP 客户端可复用 endpoint、Streamable HTTP、Header 结构和原始工具名及 schema。`exposure`、`toolExposure`、`mcp__...`、`--approve` 属于 Pi 的配置或命名。鉴权值建议全部通过环境变量注入，Pi 也支持 `${NAME}` 语法。（参考：`piagent/packages/coding-agent/src/extensions/mcp/runtime.ts:371`、`resolve-config-value.ts:271`、`args.ts:304`）

## 最终取舍与实施验收

| 选项 | 取舍 |
| --- | --- |
| 直接基于 PiAgent 升级 | 可用 TS/JS 钩子改模型可见结果，复用度高。真实上游仍会先执行，缓存抢占、离线 Mock 和 Python 数据逻辑仍需要额外工具或桥接。 |
| **Pi + 本地 Python 代理 MCP** | **推荐。** 复用已跑通的 DeepSeek 工具循环和事件接口。Python 统一四个业务工具，控制数据与回放。强制轮次预算或确切模型 payload 留给小型宿主钩子，评分器消费独立 JSONL 协议。 |
| 纯 Python 手写循环，Pi 只作 Baseline | 若公司 VM 无法运行 Node，或评测需要严格控制每条发往模型的消息、重试与预算且 Pi 扩展无法通过验收，则采用此方案。可直接复用 Python 数据层、原始回包、用例和评分协议。 |

以后续验收决定是否升为正式引擎。先用一条行情、一条公告和固定回包验证 Python stdio、双份轨迹及 `as_of`，再验证 L3 超时、空值、冲突，覆盖 DeepSeek 开思考、异常闭合和硬上限。随后小批量验证断点与重跑的一致性，再开展约 450 次评测。Wind 查询、实际吞吐和 VM 网络均超出既有运行证据。
