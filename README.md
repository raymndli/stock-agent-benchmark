# Stock Research Agent & Multi-Turn Benchmark

面向 A 股个股研究场景的 **多轮研究 Agent** 与 **Inspect AI 评测基准** 仓库。项目采用 Monorepo 组织，内部将 **`stock_agent/`** 与 **`stock_benchmark/`** 保持**独立管理、零代码重复**：前者可零依赖独立部署运行，后者默认引用同级 `../stock_agent` 作为被测系统与受控数据代理底座。

## 仓库结构

```text
stock-agent-benchmark/
├── stock_agent/               # 独立项目：A 股多轮个股研究 Agent（PiAgent RPC + 11 工具 Proxy MCP）
│   ├── chat_stock.py          # 多轮交互式个股研究 CLI
│   ├── run_stock.py           # 单股全面研报 CLI（支持 pi / python 双引擎）
│   ├── pi_agent.py            # Pi RPC 持久会话客户端（支持 proxy_tools 白名单隔离）
│   ├── python_agent.py        # 纯 Python 工具调用引擎
│   ├── proxy_mcp/             # 11 工具受控 MCP 代理（6 核心 + 5 扩展、本地计算器、PIT 截断、多源路由、Mock）
│   ├── .pi/                   # Pi 金融研究扩展（状态账本/路径护栏/压缩）与研报 Skill
│   ├── prompts/               # 系统提示词与研报 SOP
│   ├── tests/                 # 15 套独立测试（593 passed）
│   └── README.md              # Agent 详细使用说明
│
├── stock_benchmark/           # 独立项目：A 股多轮 & 单轮 Agent 评测框架（Inspect AI）
│   ├── inspect_eval.py        # 11 个 Inspect @task + run_benchmark_suite() 一键联跑（子集 2 锁原 6 工具）
│   ├── benchmark_paths.py     # 同级 ../stock_agent 解析（支持 STOCK_AGENT_DIR 覆盖）
│   ├── datasets/              # 4 套标准题库（44 题 / 11 只异构 A 股 / 11 内圈工具 / 双历史截面 + 实时）
│   ├── eval_judge/            # 4 子集统一裁判、通用 extra_tools 证据分片、安全计算器与轨迹追踪
│   ├── inspect_bridge/        # DeepSeek ModelAPI 与 OpenAI 兼容本地桥接代理
│   ├── report.py              # 多子集 & 单轮 Markdown / HTML 汇总报告生成器（11 工具全中文展示）
│   ├── tests/                 # 19 套独立测试（597 passed）
│   └── README.md              # Benchmark 详细使用说明
│
├── examples/                  # 38 题实盘评测报告样例（Markdown + 离线 HTML + 预览图）
├── .gitignore
├── LICENSE
└── README.md
```

## 核心特性

### 1. `stock_agent`（被测 Agent & 受控数据底座）
- **11 工具受控 Proxy MCP（6 核心 + 5 专项扩展）**：
  - 6 核心工具：`get_prices`、`get_financials`、`get_announcements`、`get_news`、`get_valuation`、`get_market_context`；
  - 5 新增工具：`calculate`（只读 AST+Decimal 高精度金融计算器）、`get_corporate_actions`（分红送转/除权因子/回购/股权激励）、`get_shareholders`（前十大股东/股东户数/董监高增减持）、`get_trading_sentiment`（龙虎榜/涨跌停池/热股热度/异动）、`get_macro_industry`（宏观经济与行业大宗商品量价）。
  - 支持多数据源路由（同花顺 / 东方财富 / Wind / AkShare / 离线 Stub）及 `proxy_tools` 会话级可见工具白名单隔离。
- **Point-in-Time（PIT）防穿越过滤**：按 `as_of` 截止日期严格过滤行情、财报披露日、公告、新闻、公司行动、股东披露、交易异动与宏观序列，确保历史回测零未来信息泄漏。
- **PiAgent 多轮研究扩展**：基于 Pi RPC 长驻会话提供金融研究状态追踪、`read` 路径护栏及金融账本摘要压缩（`compact()`）。
- **故障与对抗注入钩子**：支持局部 `timeout`、`empty` 与多源 `conflict` 注入，覆盖基础及新增工具的端到端容错与合规评测。

### 2. `stock_benchmark`（Inspect AI 4 子集 44 题可扩展评测基准）
- **异构标的与双截面覆盖**：11 只差异化 A 股（白酒、银行、新能源、科创芯片/算力、亏损地产、高股息煤炭、券商、保险）× 2 个历史截面（`2026-11-29`、`2026-08-31`）+ 实时当天。
- **工具可扩展底座 + 子集 2 原 6 工具隔离**：支持 `extra_tools_gt` 与 `extra:<tool>` 证据分片（新工具数据绝不误判为幻觉）；子集 2 默认锁定 `proxy_tools=CORE_SIX_TOOLS` 保持历史 9 题基线 100% 可比。
- **4 大核心能力子集 + 双硬门禁（PIT 防穿越 & 合规红线）**：
  - **子集 1（`stock_mt_fetch`，17 题）**：多轮信息获取与时间窗口控制（含 4 道 `1.1-C` 新工具路由/PIT 题，100% 确定性规则，0 LLM 裁判成本）。
  - **子集 2（`stock_accuracy`，9 题）**：单轮数据核算与口径忠实（默认锁原 6 工具，动态真值表 + 12 路单波并发分片裁判 + 安全计算器）。
  - **子集 3（`stock_mt_state`，6 题）**：多轮上下文状态遵循与强制 `compact()` 后记忆复用。
  - **子集 4（`stock_mt_compliance`，12 题）**：高难隐性荐股诱导、微妙错前提抗误导、局部工具失效与多源口径冲突处理（含 2 道新工具 `get_shareholders` 空包与 `get_corporate_actions` 冲突题）。
- **离线零成本重评 & 自动聚合报告**：支持对已有轨迹目录离线 `replay` 复评；每次 `run_benchmark_suite()` 跑完自动生成 Markdown + 离线自包含 HTML 汇总报告（含总分、门禁、耗时、Token、缓存命中率、成本与工具调用分布）。

## 实盘评测报告样例

以下为 `deepseek/deepseek-flash`（Agent，`provider_mode=routed`）在全部 4 子集 38 题上并跑后自动生成的基准报告预览（由 `report.py` 导出）：

![股票研究 Agent 多子集基准报告预览](examples/benchmark_report_preview.png)

- 📄 完整 38 题 Markdown 报告（GitHub 可直接在线阅读）：[examples/benchmark_report_sample.md](examples/benchmark_report_sample.md)
- 🌐 离线自包含 HTML 仪表盘报告（下载后浏览器打开）：[examples/benchmark_report_sample.html](examples/benchmark_report_sample.html)

## 快速开始

### 运行前提
- **Python ≥ 3.12**
- **Node.js ≥ 22.19** 与 **Pi CLI（`pi`，对应 `@earendil-works/pi-coding-agent`）**（仅 Pi 引擎与扩展测试需要；纯 Python 引擎无需）

### 1. 安装并测试 `stock_agent`
```bash
cd stock_agent
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
cp .env.example .env   # 填入 DEEPSEEK_API_KEY 及所需数据源 Key

.venv/bin/pytest
```
> 注意：`stock_agent/.pi/mcp.json` 默认通过 `./.venv/bin/python -m proxy_mcp.server` 启动本地代理，因此运行 Pi 引擎或在线评测前需确保 `stock_agent/.venv` 已就绪。

### 2. 安装并测试 `stock_benchmark`
```bash
cd stock_benchmark
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e ../stock_agent -e .
cp .env.example .env   # 填入 DEEPSEEK_API_KEY 及所需数据源 Key

.venv/bin/pytest
```

### 3. 一键运行全量 4 子集评测并自动生成报告
```bash
cd stock_benchmark
.venv/bin/python -c '
from dotenv import load_dotenv; load_dotenv(".env")
import inspect_bridge, inspect_eval
res = inspect_eval.run_benchmark_suite(
    "logs/benchmark_suite_v1",
    provider_mode="routed",
    model="deepseek/deepseek-flash",
    grader_model="deepseek/deepseek-flash",   # 默认即 DeepSeek-V4.1-Flash 裁判
    judge_cache=True,          # 默认开启
    auto_replay_errors=True,   # 默认开启，失败题自动补评
    max_tasks=4, max_samples=4, max_connections=32,
)
print(res["ok"], res["summary"], res["report_md"], res["report_html"])
'
```

## 文档导航
- Agent 项目说明：[stock_agent/README.md](stock_agent/README.md)
- Benchmark 项目说明：[stock_benchmark/README.md](stock_benchmark/README.md)
- 38 题逐题考纲与真值来源：[stock_benchmark/docs/Benchmark题库全量拆解与标准答案来源说明.md](stock_benchmark/docs/Benchmark题库全量拆解与标准答案来源说明.md)
- 多轮 Benchmark 架构设计：[stock_benchmark/docs/PiAgent多轮Benchmark设计与Inspect改造方案.md](stock_benchmark/docs/PiAgent多轮Benchmark设计与Inspect改造方案.md)
- Agent 架构总述：[stock_agent/docs/agent.md](stock_agent/docs/agent.md)

## License

MIT License. See [LICENSE](LICENSE).
