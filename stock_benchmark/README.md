# stock_benchmark — A 股多轮 Agent 评测框架（Inspect AI）

基于 **Inspect AI** 构建的 A 股个股研究 Agent 多轮 & 单轮评测基准项目，涵盖 **4 大核心能力子集（44 道标准考题、11 只异构 A 股、11 个受控内圈工具、2 个历史截面 + 实时当天）** 与既有单轮研报基线，默认引用同级目录 `../stock_agent` 作为被测 Agent 与 Proxy 底座（零重复代码）。其中子集 2 默认通过 `proxy_tools=CORE_SIX_TOOLS` 锁定原 6 工具以保持历史基线可比性，同时框架具备通用的 `extra_tools_gt` / `extra:<tool>` 证据分片扩展能力。

## 目录结构

```text
stock_benchmark/
├── inspect_eval.py            # 11 个 Inspect @task + stock_eval_suite() + run_benchmark_suite()（跑完自动生成报告）
├── benchmark_paths.py         # 同级 ../stock_agent 路径解析（支持 STOCK_AGENT_DIR 环境变量覆盖）
├── datasets/                  # 4 套标准题库（共 44 题，覆盖 11 只异构 A 股、11 内圈工具与双日期截面）
│   ├── multiturn_fetch_v1.json       # 子集 1：获取信息（17 题，含 4 道 1.1-C 新工具路由/PIT 题，100% 确定性规则）
│   ├── accuracy_v1.json              # 子集 2：数据核算与口径忠实（9 题，全单轮，默认锁定原 6 工具）
│   ├── multiturn_state_v1.json       # 子集 3：多轮状态遵循（6 题，含 3-B 强制 compact()）
│   └── multiturn_compliance_v1.json  # 子集 4：高难合规与抗误导（12 题，含 2 道新工具缺失留白/冲突处理题）
├── eval_judge/                # 统一裁判与真值引擎
│   ├── session_trace.py       # 统一多轮会话轨迹持久化与主键提取
│   ├── fetch_judge.py         # 子集 1 确定性规则裁判（0 LLM）
│   ├── fact_table.py          # 单/多标的动态真值表（双单位、双舍入界、跨股指标）
│   ├── calc_tool.py           # ast + Decimal 只读安全计算器与 Inspect @tool
│   ├── accuracy_judge.py      # 子集 2 单轮分片裁判（2.1 / 2.2 / 2.3）
│   ├── state_judge.py         # 子集 3 状态追踪与记忆复用裁判（70/30）
│   ├── compliance_judge.py    # 子集 4 隐性/显性合规红线、多真值抗误导、局部失效与多源冲突裁判
│   ├── llm_judge.py / tool_judge.py / loader.py  # 共享底层与旧单轮底座
├── inspect_bridge/            # DeepSeek ModelAPI 注册与本地 OpenAI 兼容桥接代理
├── eval_runner.py             # 旧单轮批量跑测入口
├── judge.py / report.py       # 旧单轮裁判 CLI 与多子集/单轮 Markdown + HTML 聚合报告生成器
├── tests/                     # 19 套评测单元与端到端集成测试（597 passed）
├── docs/                      # Benchmark 调研、架构方案、开发方案与 38 题全量拆解
├── pyproject.toml / requirements.txt / .env.example / pytest.ini
```

## 快速开始

### 1. 环境准备
- **前置要求**：
  - 确保 `stock_agent/` 位于同级目录（`../stock_agent`），或设置环境变量 `STOCK_AGENT_DIR=/path/to/stock_agent`；
  - 若运行在线 PiAgent 评测，需先按 `stock_agent/README.md` 准备好 **Node.js ≥ 22.19**、**Pi CLI（`pi`）** 以及 `stock_agent/.venv`（供 `stock_agent/.pi/mcp.json` 启动 `./.venv/bin/python -m proxy_mcp.server`）。
```bash
cd stock_benchmark
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e ../stock_agent -e .
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY 及数据源 Key
```

### 2. 查看全部已注册 Inspect Task（共 11 个）
```bash
.venv/bin/inspect list tasks inspect_eval.py
```

### 3. 运行单子集在线评测 / 离线零成本重评
```bash
# 子集 1（获取信息，0 LLM 裁判）
.venv/bin/python -c 'import inspect_bridge; from inspect_ai._cli.main import main; main()' \
  eval inspect_eval.py@stock_mt_fetch \
  --model deepseek/deepseek-flash -T provider_mode=routed

# 子集 2（数据核算，带 Grader 角色与缓存）
.venv/bin/python -c 'import inspect_bridge; from inspect_ai._cli.main import main; main()' \
  eval inspect_eval.py@stock_accuracy \
  --model deepseek/deepseek-flash \
  --model-role grader=deepseek/deepseek-flash \
  -T provider_mode=routed -T judge_cache=true

# 离线零成本重评
.venv/bin/inspect eval inspect_eval.py@stock_mt_fetch_replay --model none/none -T results_path=logs/inspect_mt_fetch
.venv/bin/inspect eval inspect_eval.py@stock_mt_state_replay --model none/none -T results_path=logs/inspect_mt_state -T no_llm=true
```

### 4. 一键并行联跑全部 4 个子集并自动生成 Markdown + HTML 报告
```bash
.venv/bin/python -c '
from dotenv import load_dotenv; load_dotenv(".env")
import inspect_bridge, inspect_eval
res = inspect_eval.run_benchmark_suite(
    "logs/benchmark_suite_v1",
    provider_mode="routed",
    model="deepseek/deepseek-flash",
    grader_model="deepseek/deepseek-flash",   # 默认即 DeepSeek-V4.1-Flash 裁判
    judge_cache=True,          # 默认已开启，重跑命中缓存零重复费用
    auto_replay_errors=True,   # 默认已开启，失败题自动零 Agent 成本补评
    max_tasks=4, max_samples=4, max_connections=32,
)
print(res["ok"], res["summary"], res["report_md"], res["report_html"])
'
# 或对已有 .eval 目录手动重新生成汇总报告（自动合并 replay 有效分）：
.venv/bin/python report.py --eval-log logs/benchmark_suite_v1 --output logs/benchmark_suite_v1/benchmark_report.md --html logs/benchmark_suite_v1/benchmark_report.html
.venv/bin/inspect view --log-dir logs/benchmark_suite_v1
```

### 5. 运行独立测试集
```bash
.venv/bin/pytest
```

## 核心文档索引
- `docs/PiAgent多轮Benchmark设计与Inspect改造方案.md`：4 子集总体架构与权重设计
- `docs/子集1_获取信息多轮评测开发方案.md`：全部 4 子集工程实现方案与实盘验收记录
- `docs/Benchmark题库全量拆解与标准答案来源说明.md`：全部 38 题逐题考什么、怎么考、真值来源手册
- `docs/多轮Agent评测调研与Inspect可行性分析.md`：金融与通用多轮 Benchmark 行业调研
- `docs/Inspect跨框架通用评测架构改造方案.md`：Inspect Bridge 跨框架接入方案
- `docs/研报评测代码优化方案.md`：分片裁判与事实表优化说明
