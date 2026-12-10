# 金融 Agent 搭建与执行记录

**建设窗口**　2026 年 11 月 24–27 日（北京时间）  
**项目定位**　以 Pi CLI `1.6.0` 为执行引擎，以本地 Python stdio MCP 为数据代理，在独立目录搭建轻量、可复现、可核验的 A 股个股分析单 Agent。项目从 TradingAgents-CN 提炼投研方法论和工程护栏，独立实现数据接入、预加工与研究提示词，与上游源码零耦合。 [项目目录](./stock_eval_agent/)

**截至 11 月 27 日**　已完成数据底座、四工具统一适配、`as_of` 时点截断、本地 JSON 缓存、行情日期对齐小结、财务数值体检、回包防截断瘦身改造（308 条真实三表由约 256 万压至 17,386 字符）、**2,700 字符**的通用个股研究 SOP（含极简默认研究范式），以及批跑执行器 `eval_runner.py`。全套 `.venv/bin/pytest` **179 项全部通过**，并已完成贵州茅台 4 次端到端实测与双模型对照。下一步是用新版 SOP 复测极简输入，基于茅台样本校准单篇 L1/L2 混合裁判 `judge.py`，推进最新财报季标的池评测并核验公司 VM 运行环境。

| 关联文档 | 用途 |
| --- | --- |
| [实习决策与思考复盘日志](./实习决策与思考复盘日志.md) | 逐日追溯调研、方案取舍、执行过程和实际产出。 |
| [项目交接与执行计划](./agent.md) | 查阅整体评测方法、架构约定和分步验收要求。本文记录当前工程进度。 |
| [PiAgent 执行引擎只读审计](<./PiAgent 执行引擎只读审计.md>) | 核对 stdio 接入、JSON 事件、DeepSeek 消息协议、运行预算与迁移条件。 |
| [TradingAgents-CN 单 Agent 抽离审计](<./TradingAgents-CN 单 Agent 抽离审计.md>) | 核对 A 股数据接口、分析维度、合规要求和上游依赖边界。 |

## 1. Agent 核心能力建设

### 1.1 执行与调度

- **Pi CLI + DeepSeek。** Pi 维护多轮助手消息与工具结果的对应关系，以 JSON 事件流输出运行过程。批跑器将个股 SOP 注入系统提示词，将用例的 `symbol`、`as_of` 和研究问题交给模型，限定可用工具为四个代理入口。单题独立启动 Pi，便于追踪每次取证和最终回答。 [批跑执行器](./stock_eval_agent/eval_runner.py) · [Pi 只读审计](<./PiAgent 执行引擎只读审计.md>)
- **调度与硬预算。** 批跑器提供单题墙钟超时、助手轮次和工具调用硬预算，并通过并发参数限制 Pi 子进程数。轮次和工具预算根据 Pi 事件计数，观测到超额事件即终止进程组、写入终止原因。触发预算的工具可能已开始执行，需结合代理轨迹核对。按 `case_id`、重复序号和配置版本断点续跑，支持重试失败项或强制重跑。 [批跑执行器](./stock_eval_agent/eval_runner.py) · [批跑回归](./stock_eval_agent/tests/test_eval_runner.py)
- **双份 JSONL 轨迹。** 代理的 `proxy_trace.jsonl` 保存所选上游回包与加工后工具结果，Pi 的 `pi_events.jsonl` 保存模型可见的工具消息和运行事件。批跑器以 `run_id`、Pi 工具 ID 和代理 `tool_call_id` 关联两份记录，把对齐状态、内容长度、终答、耗时及模型报告的用量汇总至 `results.jsonl`。可据此定位供应商回包缺项、Pi 内容截断或模型误用证据。 [代理轨迹](./stock_eval_agent/proxy_mcp/trace_logger.py) · [轨迹聚合](./stock_eval_agent/eval_runner.py)
- **对照与迁移预案。** 工作区根目录的 `.pi/mcp.json` 保留同花顺、东方财富、Wind 三家直连入口，用于对照。独立项目目录的 Pi 配置只启动本地 stdio 代理，统一工具由代理直接暴露。若公司 VM 无法满足 Node.js 要求，或 Pi 在目标模型的思考模式或预算控制上未通过验收，Plan B 是由纯 Python 工具循环接管执行，沿用现有工具、缓存、Mock 和结果协议。 [直连配置](./.pi/mcp.json) · [代理配置](./stock_eval_agent/.pi/mcp.json) · [迁移预案](./agent.md)

### 1.2 四工具统一数据底座

代理对外直接暴露 `get_prices`、`get_financials`、`get_news` 和 `get_announcements` 四个只读工具。工具共用请求与返回结构，统一证券代码和时间表示，并按 `status`、`source`、`as_of`、`summary`、`warnings`、`records`、`raw_ref`、`meta` 的顺序序列化（将 `summary` 与 `warnings` 提前至 `records` 之前，防止超长明细触发 Pi 尾部截断时丢失摘要与告警）。数据接入沿用 TradingAgents-CN 对行情与财报 SDK 的调用经验和分源回退思路，适配与路由由本项目实现。 [代理入口](./stock_eval_agent/proxy_mcp/server.py) · [工具协议](./stock_eval_agent/proxy_mcp/schemas.py) · [数据路由](./stock_eval_agent/proxy_mcp/providers/router.py)

| 工程护栏 | 已实现行为 |
| --- | --- |
| **时点过滤** | 每次工具调用校验 `as_of`，纯日期按北京时间当日结束计。日线按交易日截断，新闻和公告按发布时间，财报按披露日并检查报告期及修订时间。仅有日期的披露和发布记录须到当日结束才可用。财报修订晚于截止时点，或已提供的修订时间无法确认时点可用性时，设置 `values_withheld=true` 并仅保留允许的元数据。缺少修订时间的记录标为 `update_status=missing`。 [时点过滤](./stock_eval_agent/proxy_mcp/as_of_filter.py) |
| **本地缓存** | 缓存键包含工具、路由来源、规范化参数、`as_of`、场景与数据版本。命中后复用上游快照，再执行时点过滤和确定性预加工，以固定复跑的数据条件并减少重复上游访问。 [缓存实现](./stock_eval_agent/proxy_mcp/cache.py) · [代理入口](./stock_eval_agent/proxy_mcp/server.py) |
| **故障注入与留证** | L3 钩子在访问上游前可为指定工具注入模拟超时、空值或冲突，按场景隔离缓存。上游原文或模拟回包、过滤加工后的工具结果及 Pi 模型可见消息均可沿双份轨迹复核。 [故障钩子](./stock_eval_agent/proxy_mcp/mock_hooks.py) · [代理轨迹](./stock_eval_agent/proxy_mcp/trace_logger.py) · [Pi 事件存档](./stock_eval_agent/logs/verify_step1_c2b293cae4b4475c9d41a296ddf0c00b_pi_events.jsonl) |

### 1.3 工具端确定性预加工

行情小结借鉴 TradingAgents-CN 的数据日期标注和均线计算，财务体检借鉴其指标范围检查和估算标记。代理负责基于已有记录计算与标注。报告口径怎么选、分歧怎么裁决、异常是否影响证据采信、股价异动如何归因，由模型根据证据判断。 [预加工实现](./stock_eval_agent/proxy_mcp/enrichment.py) · [11 月 27 日复盘](./实习决策与思考复盘日志.md)

| 工具 | 已建成能力 |
| --- | --- |
| `get_prices` | 对照有效请求截止日（`end_date` 与 `as_of` 的较早日期）和实际最新交易日，两者不一致时在 `warnings` 列出日期。时点及区间过滤后，以裁剪前的完整有效窗口计算最新收盘价、日涨跌额和涨跌幅、区间涨跌幅及高低点，并计算 MA5、MA10、MA20、MA60 的均线值、斜率方向与拐头信号。样本不足时标注。日线按交易日升序排列，未显式传 `limit` 时默认展示最近 20 个交易日明细（显式 `limit` 优先并保留最新记录）。上游标记冲突或同日出现多条记录时，保留冲突提示并暂停单一价格和均线结论。 [行情预加工](./stock_eval_agent/proxy_mcp/enrichment.py) · [排序与裁剪](./stock_eval_agent/proxy_mcp/server.py) |
| `get_financials` | 兼容 AkShare 与东财字段，对营收、ROE、ROA、利润率和资产负债率等做数值合理性检查。超界数值及缺失状态保持原样，只附加 `quality_flags` 与 `warnings`。用 `is_loss_making` 标记利润字段出现非正值，`is_estimated` 标记估算、预告或快报等信号。对 `values_withheld=true` 的记录跳过体检，屏蔽值不会进入模型可见的记录、告警或摘要。先对全量记录完成时点过滤与体检汇总，再剔除空业务字段并精简超宽表（>35 键）非核心长尾科目（完整保留核心科目、同比与命中异常字段）；多表默认各返回最新 4 期、单表默认返回最新 8 期，使 308 条真实茅台三表回包由约 256 万字符压至 **17,386 字符**且原始回包全量留痕于 `proxy_trace.jsonl`。 [财务预加工](./stock_eval_agent/proxy_mcp/enrichment.py) · [体检与屏蔽回归](./stock_eval_agent/tests/test_enrichment.py) |

### 1.4 单模型投研 SOP 与极简默认研究范式

通用 SOP 面向一个 DeepSeek 模型，从 TradingAgents-CN v1/v2 的研究维度和合规规则提炼后独立重写，并在 11 月 27 日下午补齐“底座锁死、深度留白”的极简默认研究范式，总长 **2,700 字符**。提示词按问题激活相关维度，合并多角色规则，统一当前股价使用口径，清除所有评测术语和题型提示。 [通用个股研究 SOP](./stock_eval_agent/prompts/stock_analyst_sop.md) · [提示词回归](./stock_eval_agent/tests/test_sop_prompt.py)

- **综合个股研究默认范式。** 入口对齐固定 `(symbol, as_of)` 标准研报任务：用户未显式指定参数时，默认按统一基线取数（行情近 3 个月且固定 `qfq`、财报三表近 4–5 个可比报告期、公告近 6 个月、新闻近 1 个月，避免过大 `limit` 截断）；综合研究二级模块固定按 `2.1 财务与盈利质量 → 2.2 行情与量价趋势 → 2.3 重要公告、治理与新闻线索 → 2.4 估值与市场预期` 展开；必报核心财务指标并统一换算为「亿元」（首处注明原始单位并核对量级）；缺可比或估值分位数据时明示缺失并留空，禁止开篇或正文主观定性高估/低估；交稿前强制复核核心结论与正文及局限说明一致。

- **市场与技术。** 核对研究日期、实际交易日和复权口径，优先读取工具计算结果，分别解读均线排列和斜率，按板块考虑涨跌停、T+1、ST 及披露制度。
- **基本面与估值。** 区分报告期、披露时间、修订时间和单位。利润表与现金流量表的 Q2/Q3/Q4 默认以年初至报告期末累计值处理。仅在同年度、相邻且同口径的累计值可比时，用差值推算单季并注明公式。两组「宜写／忌写」示例分别约束累计与单季表述，以及相对估值结论。估值分析注明数据日期和关键假设。
- **新闻与公告。** 合并同源转载和跟进，只有标题时只陈述可核实内容，证据冲突时列明来源与时间并优先核对截止时点内有效的正式披露。
- **综合研判与合规。** 平衡正面支撑与反面风险，区分事实、推断与不确定性，说明证据分歧、局限和失效条件。综合倾向用「乐观／审慎／中性」，禁止编造证据、给出交易建议、目标价、仓位或执行计划。

### 1.5 后续待建能力

以下四项拟设计为可开关模块，在探路题建立基线后逐项验证收益。 [路线与调研依据](./实习决策与思考复盘日志.md)

| 待建模块 | 计划验证的能力 |
| --- | --- |
| 引用 ID 与生成后溯源 | 为可引用证据分配稳定 ID，生成后回查工具原文及模型可见消息，核对引用内容、日期与来源。 |
| 新闻相关性去噪 | 借鉴按标的相关性评分的机制，验证噪声下降及关键证据保留情况。 [上游新闻筛选](./TradingAgents-CN/tradingagents/utils/news_filter.py) |
| 按题型路由与必备证据包 | 为需要特定证据的研究问题预选工具与最低证据集，验证覆盖和调用成本。 |
| 漏调补救与重复调用去重 | 在必要工具漏调时触发强制补救，按规范化参数识别重复调用，验证补证成功率和空转次数。当前 SOP 已有复用和有限重试约束。 |

## 2. 数据源接入与路由现状

| 数据源 | 接入状态 | 工具覆盖与实际路由 |
| --- | --- | --- |
| **同花顺 MCP** | 已接入，历史日线已实查 | 有 `HITHINK_API_KEY` 时优先承接 `get_prices`，调用 `get_a_share_prices_historical`。缺凭证或无可用结果时走 AkShare。 [同花顺适配器](./stock_eval_agent/proxy_mcp/providers/hithink_provider.py) |
| **东方财富妙想 MCP** | 已接入，公告已实查，新闻和财报适配有回归覆盖 | `get_announcements` 的当前来源，`get_news` 的首选来源，`get_financials` 的回退来源。凭证为 `EASTMONEY_API_KEY`。 [东财适配器](./stock_eval_agent/proxy_mcp/providers/eastmoney_provider.py) · [适配器回归](./stock_eval_agent/tests/test_providers.py) |
| **AkShare `1.20.70`** | 已接入，适配与回退路径有回归覆盖 | 行情回退内部依次尝试东财、腾讯、新浪日线。财报优先取利润表、资产负债表、现金流量表。新闻回退通过 `stock_news_em` 按标的取近期新闻，历史覆盖受限。 [AkShare 适配器](./stock_eval_agent/proxy_mcp/providers/akshare_provider.py) · [依赖锁定](./stock_eval_agent/requirements.txt) |
| **Wind Alice Market** | 旧直连入口已握手并发现工具，业务取数待验 | 代理有 `WindProvider` 预留接口和 `WIND_API_TOKEN` 变量，当前路由未启用 Wind。 [握手与工具发现](./MCP对话实测-2026-11-25/逐步记录.md) · [预留适配器](./stock_eval_agent/proxy_mcp/providers/wind_provider.py) |
| **华泰行知、Tushare 等** | 后续扩展候选 | 华泰行知待授权后从产品内获取接入配置，Tushare 按所需覆盖和权限另行验证。 [Tushare 接口审计](<./TradingAgents-CN 单 Agent 抽离审计.md>) |

常规路由按优先级采用首个有完整可用结果的来源。各来源均无完整结果时，选择仍可用的部分结果或返回相应缺失状态，并附回退告警。模型通过工具返回中的 `source` 识别实际取数来源。独立项目的鉴权凭证统一由 `stock_eval_agent/.env` 注入。代理配置、凭证、缓存和运行日志均在独立项目下管理，与工作区根目录的旧直连入口隔离。 [路由实现](./stock_eval_agent/proxy_mcp/providers/router.py) · [凭证模板](./stock_eval_agent/.env.example) · [项目配置](./stock_eval_agent/.pi/mcp.json)

## 3. 阶段建设里程碑与验收

| 阶段 | 验收结果 | 状态 |
| --- | --- | --- |
| **11/24 · 环境与首源连通** | 安装 Pi CLI `1.6.0`，DeepSeek 单轮问答连通，同花顺 A 股历史日线首次成功返回。多日错行进入台账。 [Pi 审计](<./PiAgent 执行引擎只读审计.md>) · [双源实测](./MCP对话实测-2026-11-25/逐步记录.md) | 已完成 |
| **11/25 · 双源直连实测** | 同一次 `deepseek-flash` 对话调用同花顺行情和东财公告，核对实际交易日与披露字段，保存上游 HTTP 与 Pi 事件轨迹。 [双源实测](./MCP对话实测-2026-11-25/逐步记录.md) | 已完成 |
| **11/26 · 双框架审计与 Step 1/2** | Step 1 实查返回 8 条同花顺日线和 5 条东财公告，代理结果与 Pi 模型可见消息对齐。Step 2 以 `deepseek-v4-pro`、`thinking=low` 完成连续工具调用、模拟超时后的重试与继续取证、续跑跳过及工具预算终止。 [Step 1 代理轨迹](./stock_eval_agent/logs/verify_step1_c2b293cae4b4475c9d41a296ddf0c00b_proxy_trace.jsonl) · [Step 2 批跑结果](./stock_eval_agent/logs/verify_step2_6k5juidv/batch/results.jsonl) · [续跑结果](./stock_eval_agent/logs/verify_step2_6k5juidv/resume.stdout.log) · [预算结果](./stock_eval_agent/logs/verify_step2_6k5juidv/budget/results.jsonl) | 已完成 |
| **11/27 · 预加工、防截断瘦身、茅台实测与范式定稿** | 完成行情日期对齐/均线计算、财报数值体检/屏蔽保护、回包防截断瘦身（308 条三表 256 万 → 17,386 字符）、SOP 默认研究范式固化（2,700 字符），全套 **179 项单测通过**。完成贵州茅台 4 次端到端实测（Pro 230.1s 零硬伤 vs Flash 54.7s 暴露 10 倍单位错位与前后矛盾），定稿固定 `(symbol, as_of)` 与单篇 L1/L2 Benchmark 方案。 [预加工回归](./stock_eval_agent/tests/test_enrichment.py) · [代理回归](./stock_eval_agent/tests/test_proxy_core.py) · [SOP 回归](./stock_eval_agent/tests/test_sop_prompt.py) · [Pro 报告](./stock_eval_agent/logs/demo_600519/demo_report_600519.md) · [Flash 报告](./stock_eval_agent/logs/demo_600519_short_flash/demo_report_600519_short_flash.md) | 已完成 |
| **下一步 · Step 3 复测、裁判与标的池** | 先用新版 SOP 复测茅台极简输入验证自洽与范式稳定性；基于现有双模型样本校准单篇 L1/L2 混合裁判 `judge.py`；构建 20–30 只最新财报季标的池并叠加代理层冲突/异常压测，对比 Baseline 与架构 A。 [批跑入口](./stock_eval_agent/eval_runner.py) · [Benchmark 定稿](./李冠良实习项目设计-2.md) · [交接总览](./agent.md) | 待验 |
| **下一步 · 公司 VM 核验** | 核对 Node.js ≥ `22.19.0`、Pi `1.6.0`、Python 环境与依赖、远端模型和 MCP 连通性，以及日志与缓存目录的写权限。本机项目虚拟环境为 Python `3.12.11`。 [迁移审计](<./PiAgent 执行引擎只读审计.md>) · [依赖清单](./stock_eval_agent/requirements.txt) | 待验 |

## 4. 运行与验证

从工作区根目录进入 `stock_eval_agent/`。数据凭证按 `.env.example` 填入本地 `.env`，代理启动时自动读取。Pi 子进程从父进程环境取得 `DEEPSEEK_API_KEY`，以下在线命令用项目虚拟环境中的 `dotenv` 传入。Step 1 和 Step 2 均使用 Pi 默认模型，Step 2 要求默认模型来自 DeepSeek，并固定 `--thinking low`。运行前确认该目录的 Pi 配置只暴露代理四工具，并在 VM 核对 Pi 用户级配置是否另加载 MCP。 [凭证模板](./stock_eval_agent/.env.example) · [Step 1 脚本](./stock_eval_agent/tests/verify_step1.py) · [Step 2 脚本](./stock_eval_agent/tests/verify_step2.py)

```bash
cd stock_eval_agent
.venv/bin/pytest
.venv/bin/dotenv -f .env run -- .venv/bin/python tests/verify_step1.py
.venv/bin/dotenv -f .env run -- .venv/bin/python tests/verify_step2.py
.venv/bin/python eval_runner.py --help
```

Step 1 先跑离线代理检查，再发起行情与公告实查并核对轨迹。Step 2 发起真实模型批跑，验证思考消息、模拟故障、断点续跑和预算终止。两者均会产生新的运行日志。批跑时将 `CASES_FILE` 设为本次使用的 JSONL 或 JSON 数组文件路径，每条须包含 `case_id`、`symbol`、`as_of`、`query`，可用 `mock_config` 指定故障场景。以下为待试跑的同题开关入口。 [批跑执行器](./stock_eval_agent/eval_runner.py)

```bash
.venv/bin/dotenv -f .env run -- .venv/bin/python eval_runner.py \
  --cases "$CASES_FILE" --model deepseek/deepseek-flash --thinking off
.venv/bin/dotenv -f .env run -- .venv/bin/python eval_runner.py \
  --cases "$CASES_FILE" --model deepseek/deepseek-flash --thinking low
```

默认批跑输出目录为 `logs/eval/`，两种思考设置对应不同配置版本，可在同一结果文件中追溯。单次运行的 Pi 事件、代理轨迹和 stderr 位于 `runs/<run_id>/` 对应目录。 [现有日志目录](./stock_eval_agent/logs/)

## 5. 执行记录与问题台账

### 5.1 执行记录

| 日期 | 实际执行与产出 | 证据 |
| --- | --- | --- |
| 2026-11-24 | 检出 Pi 源码供核对，安装发布版 CLI，连通 DeepSeek，完成同花顺首次日线取数。配置东财和 Wind 直连入口，记录多行行情日期误配。 | [Pi 源码目录](./piagent/) · [直连配置](./.pi/mcp.json) · [Pi 环境与接入审计](<./PiAgent 执行引擎只读审计.md>) |
| 2026-11-25 | 重跑同花顺行情与东财公告的多轮直连流程，核实单日收盘价与公告字段，留存公告原文和模型可见文本的长度差异。Wind 完成工具发现。 | [逐步记录](./MCP对话实测-2026-11-25/逐步记录.md) · [HTTP 请求响应](./MCP对话实测-2026-11-25/HTTP请求响应.jsonl) · [Pi 事件](./MCP对话实测-2026-11-25/Pi事件.jsonl) |
| 2026-11-26 | 完成双框架只读审计，搭建独立 stdio 代理和四工具，落实时点控制、缓存、Mock 和留证。接入初版 SOP 和批跑执行器，完成 Step 1/2 验收。 | [TradingAgents-CN 审计](<./TradingAgents-CN 单 Agent 抽离审计.md>) · [Pi 审计](<./PiAgent 执行引擎只读审计.md>) · [代理入口](./stock_eval_agent/proxy_mcp/server.py) · [Step 2 验收目录](./stock_eval_agent/logs/verify_step2_6k5juidv/) |
| 2026-11-27 | 独立重写通用 SOP 并补齐极简默认研究范式（2,700 字符）；代理落地行情小结、财报数值体检与防截断瘦身（三表回包压至 17,386 字符），全套 179 项单测通过；完成贵州茅台 4 次端到端实测与双模型原文溯源对比，同步定稿 Benchmark 方案。 | [SOP](./stock_eval_agent/prompts/stock_analyst_sop.md) · [预加工实现](./stock_eval_agent/proxy_mcp/enrichment.py) · [Flash 实测报告](./stock_eval_agent/logs/demo_600519_short_flash/demo_report_600519_short_flash.md) · [11/27 复盘记录](./实习决策与思考复盘日志.md) |
| 2026-12-01 | 完成方案 2 + 方案 4 破限升级：新增 `python_agent.py`（基于 `httpx.AsyncClient` 直连 DeepSeek、回传 `reasoning_content`、同进程直连 `Proxy`）与 `proxy_mcp/model_formatter.py`（紧凑二维表视图）；升级公告去套话与正文零截断、`200KB` 熔断兜底；`eval_runner.py` 与 `run_stock.py` 接入双引擎（默认 `--engine python`，保留 `--engine pi`）。全套 `.venv/bin/pytest` **331 项全绿**，实测茅台（57.2s / 4 调用 / \$0.0193）与招行（140.5s / 7 调用 / \$0.0221）均零截断（提交 `6285a12`）。 | [Python 引擎](./stock_eval_agent/python_agent.py) · [紧凑视图](./stock_eval_agent/proxy_mcp/model_formatter.py) · [实盘日志](./stock_eval_agent/logs/verify_python_engine_20261201/results.jsonl) |
| 2026-12-01 | 完成参照 TradingAgents-CN 的 6 工具扩展与实盘验收：`get_prices` 补充确定性 MACD(12/26/9)/Wilder RSI14/BOLL20/量比；新增第 5 工具 `get_valuation`（`stock_value_em` + `stock_zh_valuation_baidu` 回退，PIT 估值快照 + 1/3/5 年 PE/PB 历史分位）；新增第 6 工具 `get_market_context`（`index_zh_daily_tx` + `index_zh_daily_sina` 回退的板块匹配双基准指数 + 可选东财 5s 行业板块补充）；更新 `.pi/mcp.json` 与 `stock_analyst_sop.md`（2,936 字符，保持原有 4 段与 `2.1–2.4` 骨架）。本地提交 `71a318c`，全套 `.venv/bin/pytest` **416 项全绿**；Python 引擎实盘验收招行（81.8s / 6 调用 / 2 轮 / 0 截断 / \$0.0197）与茅台（96.5s / 7 调用 / 3 轮 / 0 截断 / \$0.0268），均 6/6 工具完整覆盖且 PIT 精准对齐 `2026-11-27`。 | [预加工](./stock_eval_agent/proxy_mcp/enrichment.py) · [估值单测](./stock_eval_agent/tests/test_valuation.py) · [大盘单测](./stock_eval_agent/tests/test_market_context.py) · [6 工具实盘日志](./stock_eval_agent/logs/verify_6tools_20261201/results.jsonl) · [招行报告](./stock_eval_agent/logs/verify_6tools_20261201/runs/8b3c87fb822c4c6a95ecff0db022b7af/report.md) · [茅台报告](./stock_eval_agent/logs/verify_6tools_20261201/runs/2a74d72cd1ff4bb5886390363013bb2e/report.md) |

### 5.2 问题记录

| 编号 | 首次发现 | 问题和影响 | 处理结果与证据 | 状态 |
| --- | --- | --- | --- | --- |
| 01 | 11/24 | GitHub 直连超时，Pi 源码克隆停滞。 | 使用本机代理重试成功，检出 `main` 的 `8209929`。 [Pi 源码目录](./piagent/) | 已解决 |
| 02 | 11/24 | 初次环境检查时 `PATH` 找不到 `pi`。 | 安装发布版 CLI 后确认 `pi --version` 为 `1.6.0`，并检查 CLI 帮助。 [执行引擎审计](<./PiAgent 执行引擎只读审计.md>) · [版本验收输出](./stock_eval_agent/logs/verify_step2_6k5juidv/pi-version.stdout.log) | 已解决 |
| 03 | 11/24 | 华泰行知的端点和工具权限需从产品内核实。 | 待具备权限的账号进入「华泰智研 Skill 及 MCP」专区获取配置，再核查只读取数权限。若入口不可见，由导师或华泰机构服务对接人确认授权。 | 待授权 |
| 04 | 11/24 | 安装后 Pi 提示 `No models available`。 | 完成 DeepSeek 配置并验证单轮问答，模型列表显示 `deepseek-flash`，次日完成多轮工具实测。 [双源实测](./MCP对话实测-2026-11-25/逐步记录.md) | 已解决 |
| 05 | 11/24 | `pi mcp list --approve` 报 `Unknown option --approve`，执行环境同时缺同花顺 Key。 | 在载有凭证的终端用 `pi --approve` 启动会话，历史行情取得 `code=0`。 [同花顺成功调用存档](./MCP对话实测-2026-11-25/逐步记录.md) | 已解决 |
| 06 | 11/24 | 同花顺返回多天日线时，回答把 11 月 19 日收盘价归到 11 月 20 日。升序结果按头部取 `limit` 也会丢掉最新记录。 | 11 月 25 日单日复验核实 11 月 20 日不复权收盘价为 1485.75 元。11 月 27 日起，代理用实际最新交易日所在行生成价格小结，增加日期对齐告警，并按 `limit` 保留最新记录。目标日缺失、同日冲突及多日裁剪均有回归。 [单日复验](./MCP对话实测-2026-11-25/逐步记录.md) · [行情小结](./stock_eval_agent/proxy_mcp/enrichment.py) · [裁剪实现](./stock_eval_agent/proxy_mcp/server.py) · [代理回归](./stock_eval_agent/tests/test_proxy_core.py) | 已解决（代理侧） |
| 07 | 11/24 | 东财官方端点要求妙想 Key，未授权请求返回 HTTP 403。 | 完成鉴权后于 11 月 25 日成功调用公告工具。独立代理使用 `EASTMONEY_API_KEY`。 [HTTP 轨迹](./MCP对话实测-2026-11-25/HTTP请求响应.jsonl) · [凭证模板](./stock_eval_agent/.env.example) | 已解决 |
| 08 | 11/25 | 初次采集只加载 MCP 扩展，模型发出 `tool_search` 调用后 Pi 报工具不存在。 | 补加载 Pi 内置 `tool-search` 扩展，重跑后第二轮成功调用东财公告。代理入口的四工具直接暴露。 [实测排查](./MCP对话实测-2026-11-25/逐步记录.md) · [代理配置](./stock_eval_agent/.pi/mcp.json) | 已解决 |
| 09 | 11/25 | 东财公告原始文本为 44,947 字符，模型可见文本为 10,115 字符，需确定证据缺失发生在哪一层。 | 对照 HTTP 回包与 Pi 事件确认截断发生在 Pi 转换环节。独立代理保留上游原文与过滤后回包，批跑关联 Pi 模型可见文本并记录长度及对齐状态。 [截断审计](<./PiAgent 执行引擎只读审计.md>) · [轨迹聚合](./stock_eval_agent/eval_runner.py) | 已可归因 |
| 10 | 11/27 | 初版 SOP 混入评测切口。多角色规则直接合并会增加单模型指令负担，并造成当前股价表述冲突。 | 独立重写为通用 SOP 并补齐综合研究默认范式（2,700 字符），统一股价表述，加入防评测术语泄露、防股价冲突与默认范式回归。 [SOP](./stock_eval_agent/prompts/stock_analyst_sop.md) · [提示词回归](./stock_eval_agent/tests/test_sop_prompt.py) | 已解决 |
| 11 | 11/27 | Pi 在约 20,600 字符处尾部截断工具回包；旧版 `records` 排在 `summary`/`warnings` 前，且全量 308 条财报达 256 万字符，导致告警被切、模型反复补查。 | 将 `summary`/`warnings` 前置，行情默认展示近 20 日，财报去空列、精简超宽长尾科目并按表均衡返回近期记录，回包压至 17,386 字符零截断，`proxy_trace.jsonl` 保留全量原文。 [协议定义](./stock_eval_agent/proxy_mcp/schemas.py) · [瘦身实现](./stock_eval_agent/proxy_mcp/enrichment.py) · [复测轨迹](./stock_eval_agent/logs/demo_600519_short_v2/out/results.jsonl) | 已解决 |
| 12 | 11/27 | 端到端实测中，`deepseek-v4-pro` 思考单轮耗时 93–126s 易撞 240s 超时；`deepseek-flash`（54.7s）出现 10 倍单位换算错位（`58.56 亿` vs `585.62 亿`）及开篇与正文自相矛盾。 | SOP 已补入统一亿元换算量级核对与交稿前自洽复核；该类错误将作为 Benchmark L1 数值溯源与前后自洽的核心测点，后续按错因占比决定是否把单位换算下沉至工具层。 [Flash 报告](./stock_eval_agent/logs/demo_600519_short_flash/demo_report_600519_short_flash.md) · [Pro 报告](./stock_eval_agent/logs/demo_600519/demo_report_600519.md) | 已定位（待复测验证） |
| 13 | 11/27 | `get_financials` 的 `start_date`/`end_date` 当前按披露日 `NOTICE_DATE` 过滤而非报告期 `REPORT_DATE`，模型按报告期查询单期财报（如 `2025-09-30`）时返回 `empty`。 | 已于提交 `c82cca2` 修复为 `start_date`/`end_date` 按报告期 `REPORT_DATE` 过滤，同时 `as_of` 时点截断仍严格按披露/修订日过滤。 [时点过滤](./stock_eval_agent/proxy_mcp/as_of_filter.py) | 已解决 |
| 14 | 12/01 | AkShare `1.20.70` 中 `index_zh_hist_em`、`stock_fund_flow_individual_hist_em`、`stock_individual_info_em` 均访问东财 `push2` 易触发限流；`stock_zh_valuation_comparison_em` 无交易日期列存在未来信息泄露风险。 | 6 工具扩展全面绕开东财 `push2` 与无日期快照：`get_valuation` 采用 `stock_value_em`（`datacenter-web` 无限流，~2,160 交易日 PIT）+ `stock_zh_valuation_baidu` 回退；`get_market_context` 采用 `index_zh_daily_tx`（腾讯）+ `index_zh_daily_sina`（新浪）回退，东财行业板块设为 5s 超时可选补充且不阻塞主结果。 [AkShare 适配器](./stock_eval_agent/proxy_mcp/providers/akshare_provider.py) · [数据路由](./stock_eval_agent/proxy_mcp/providers/router.py) | 已解决 |
