# stock_agent — A 股多轮个股研究 Agent 项目

基于 **PiAgent（RPC 持久会话 + 金融研究扩展）** 与 **11 工具受控 Proxy MCP 数据底座（6 核心基础工具 + 5 专项扩展工具）** 构建的独立 A 股个股研究与多轮对话 Agent 项目，零依赖评测代码，可独立安装、运行与测试。

## 目录结构

```text
stock_agent/
├── chat_stock.py              # 多轮交互式个股研究 CLI（Pi RPC 会话）
├── run_stock.py               # 单只股票全面研报运行 CLI（支持 pi / python 引擎）
├── pi_agent.py                # PiStockSession RPC 客户端与环境构建（支持 proxy_tools 白名单隔离）
├── python_agent.py            # 纯 Python 工具调用引擎
├── agent_runtime.py           # Agent 通用运行底座（解耦自原 eval_runner）
├── proxy_mcp/                 # 11 工具 MCP 代理层（时点过滤、缓存、富化、脱敏、多源路由、本地计算器）
│   ├── server.py              # MCP stdio 服务入口
│   ├── schemas.py             # 11 工具 Pydantic 请求/响应 Schema（extra=forbid）与 TOOL_METADATA
│   ├── calculator.py          # 只读 AST + Decimal 高精度金融计算器
│   ├── as_of_filter.py        # Point-in-Time 防未来数据泄漏过滤
│   ├── enrichment.py          # 财务/估值/基准超额收益指标计算
│   ├── model_formatter.py     # 面向模型的紧凑格式化器
│   ├── mock_hooks.py          # 故障/空包/冲突 Mock 注入钩子
│   ├── cache.py / trace_logger.py
│   └── providers/             # AkShare / HiThink / Eastmoney / Wind / Stub 路由
├── .pi/                       # Pi 运行配置与金融研究扩展
│   ├── extensions/stock-research/  # 状态追踪、read 路径护栏、金融研究账本压缩
│   ├── skills/                # 个股全面研报 Skill
│   ├── mcp.json               # 11 工具直暴露 MCP 配置
│   └── settings.json          # Pi 会话与压缩默认配置
├── prompts/                   # 系统提示词与研报 SOP
│   ├── stock_chat_system.md
│   ├── stock_analyst_sop.md
│   └── stock_multiturn_addon.md
├── tests/                     # 15 套独立单元与扩展测试（593 passed）
├── docs/                      # 核心 Agent 架构设计、审计与搭建文档
├── pyproject.toml / requirements.txt / .env.example / pytest.ini
```

## 快速开始

### 1. 环境准备
- **运行前提**：
  - **Python ≥ 3.12**（`stock_agent/.pi/mcp.json` 默认通过 `./.venv/bin/python` 拉起本地 Proxy MCP，因此需在 `stock_agent/` 下创建 `.venv`）
  - **Node.js ≥ 22.19** 与 **Pi CLI（`pi`，对应 `@earendil-works/pi-coding-agent`）**：用于运行 Pi RPC 多轮会话（`chat_stock.py`、`run_stock.py --engine pi`）及执行扩展测试（`node --test tests/test_pi_extension.mjs`）。纯 Python 引擎（`--engine python`）无需 Pi CLI。

```bash
cd stock_agent
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY 及所需行情/数据源 Key
```

### 2. 启动多轮研究对话 / 单股研报
```bash
# 多轮交互式个股研究（Pi RPC）
.venv/bin/python chat_stock.py --symbol 600519.SH --as-of 2026-11-29

# 生成单只股票全面分析研报
.venv/bin/python run_stock.py --symbol 600519.SH --as-of 2026-11-29 --engine pi
```

### 3. 运行独立测试集
```bash
.venv/bin/pytest
```

## 核心文档索引
- `docs/agent.md`：Agent 能力与系统设计总述
- `docs/个股分析Agent搭建.md`：6 工具底座与个股分析搭建指南
- `docs/PiAgent架构回归与多轮个股分析改造方案.md`：PiAgent 多轮会话与金融账本压缩架构方案
- `docs/PiAgent 执行引擎只读审计.md`：PiAgent 执行层与协议审计
- `docs/金融Agent搭建与执行记录.md`：搭建过程与阶段实测记录
