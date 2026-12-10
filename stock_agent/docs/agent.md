# 金融个股分析 Agent 与 Benchmark 实习项目交接文档

> **最后同步：2026-12-01 17:15｜给新对话 AI 的阅读说明**
> 本文档是本项目的最新总控交接文件。前置调研、双框架只读审计、单 Agent 底座搭建、工具确定性预加工、回包防截断改造、SOP 默认研究范式固化、TradingAgents-CN 对齐的纯 `(symbol, as_of)` 输入契约、单股入口 `run_stock.py`、4 模型 × 3 只代表性 A 股（12 篇）稳定性与质量对比实测、**纯 Python 异步工具循环 + 200KB 破限与数据提纯升级（方案 2 + 方案 4）**、**参照 TradingAgents-CN 的 6 工具扩展（技术指标深化 + `get_valuation` + `get_market_context`）**，以及最终版 Benchmark 细则（数值核查与工具调用合理性，见 [benchmark设计.md](./benchmark设计.md)）均**已完成**。
> 请你直接基于本文档的既有定稿从 **Step 3.2（搭建 `judge.py` 与 `report.py` 混合裁判）** 继续推进，**切勿推翻已定架构，也不要回退到旧版的“自由自然语言问答 / 主观 L3 / 全量 `pass^3`”方案**。
> 协作分工规则：所有 `.md` 文档由 **Gemini 直接撰写维护**，所有代码与单测修改交给本地 **OpenAI Codex CLI**（固定 `-m gpt-6.2-sol`）执行（详见 [GEMINI.md](./GEMINI.md)）。

---

## 1. 项目定位与已定稿设计逻辑

- **项目背景**：1 个月实习结项/转正项目，本机调试验证完成后迁移至公司生产环境虚拟机运行。
- **核心原则**：“小而硬、可落地、可复用”——不做泛泛的主观打分，聚焦个股综合研究场景下的 **执行可靠性、事实准确性与取证逻辑严谨度**，并沉淀一套可复用于其他金融 Agent 的标准化评测方法论。

### 1.1 任务入口与被测 Agent 架构（已定稿）
- **固定标准入口**：对齐 TradingAgents-CN，入口固定为 `(symbol, as_of)`（即指定股票代码与研究截止日期的标准个股综合研究任务），不做发散的自由自然语言问答。
- **架构 A（纯 Agent + 本地统一代理 MCP + SOP 默认范式）**：
  - 首轮取数、动态补查、去噪采信与综合分析均由 Agent 自主决策，保留完整工具调用链路以利评测暴露真实短板；
  - 确定性计算与防呆持续下沉至代理层；
  - 将“Python 硬编码预取流水线（架构 B）”留作后续评测定位短板后的工程优化选项。
- **SOP 默认研究范式（底座锁死、深度留白）**：
  - **默认取数基线**（未显式指定时生效）：行情查截至 `as_of` 近 3 个月且固定前复权（`qfq`）、大盘基准查同窗近 3 个月、财报查三表近 4–5 个可比报告期、估值不传过窄起止日以获取完整 1/3/5 年历史分位、公告查近 6 个月、新闻查近 1 个月，避免传入过大 `limit` 导致截断；
  - **统一输出骨架**：一级四段（核心结论 / 核心依据与数据明细 / 分歧、局限与失效条件 / 后续观察点）；综合研究二级模块固定按 `2.1 财务与盈利质量 → 2.2 行情与量价趋势（含 MACD/RSI/BOLL/量能与双基准相对强弱） → 2.3 重要公告、治理与新闻线索 → 2.4 估值与市场预期（优先引用估值快照与 1/3/5 年分位）` 展开；必报核心财务指标并统一换算为「亿元」（首处注明原始单位并核对量级）；缺可比或估值分位时明示缺失并留空，禁在开篇或正文主观定性高估/低估；
  - **交稿前自洽核对**：核心结论中的数值、单位、口径与估值定性必须与正文及局限说明完全一致。

### 1.2 Benchmark 最终定稿方案（详见 [李冠良实习项目设计-2.md](./李冠良实习项目设计-2.md)）
1. **单篇研报即判 L1 + L2 + 独立效率面板（舍弃主观 L3）**：
   - 每次单次运行产出三份对齐产物：**研报成稿 + `proxy_trace.jsonl` + `pi_events.jsonl`**，一次性完成评估：
   - **Level 1（执行、事实与合规底线｜规则脚本为主）**：`L1.1` 执行完整性（含未来开放写权限时的临时文件/环境洁净度开关）、`L1.2` 工具与入参合规（含 `as_of` 与默认基线）、`L1.3` 时点合规（PIT + 非交易日对齐）、`L1.4` 关键数值/单位换算与出处溯源、`L1.5` 监管合规红线、`L1.6` 结构完整与全文前后自洽。
   - **Level 2（取证规范与逻辑严谨度｜跨行业通用 Checklist）**：`L2.1` 累计/单季口径与倒推公式、`L2.2` 多源与口径冲突采信（公告优先于软文）、`L2.3` 工具告警/异常/缺口响应（缺证留白不脑补）、`L2.4` 归因克制与正反平衡（有原文依据且时间线不倒置）。
   - **独立效率与成本面板**（不混入质量分）：端到端耗时、工具总调用次数、重复/无效调用率、Token 消耗与单篇成本。
2. **工具硬规则 vs Benchmark 边界**：代理层已用 Python 实现的确定性逻辑由 `pytest` 验收，Benchmark 对确定性字段仅作低成本自动防抄错溯源护栏；核心聚焦 6 个 Agent 自主决策环节（首轮传参、动态补查止损、去噪与冲突采信、跨表换算推导、特征筛选与缺证克制、多空综合与全文自洽）。
3. **数据集与加压收口**：
   - 精选 **20–30 只最新财报季 A 股**（防背题），叠加代理层 **2 类数据/环境加压**（多源冲突态、接口异常态），扩充至 **60–90 篇完整研报**；
   - 因入口固定为 `(symbol, as_of)`，**舍弃原提问层 2 类扰动**（故意缺条件、错误观点诱导）；
   - **`pass^3`** 降级为抽取 **5–10 只核心代表股**的局部稳定性抽检，不再作为全量单篇评分前提。
4. **L2 正确答案来源（动态真值为主）**：`L2.1`（缓存计算标准单季值与复权基准）、`L2.3`（直接解析本次 `proxy_trace.jsonl` 的告警与缺口）、`L2.4`（对照原文时间线与证据支撑）及 Mock 注入冲突均**零人工自动生成**；仅真实样本的客观多源冲突做极轻人工复核。
5. **客观化裁判与闭环**：规则脚本核数溯源 + 原子化二元 Checklist（`Pass / Fail / N/A`，强制附原句与工具回包依据）+ 随机抽 **15–30 篇**人工盲标对齐（目标 **Cohen's Kappa > 0.80**）+ 四类标准错因归因（选工具 / 参数执行 / 异常未处理 / 引用或推理错）+ Top 1 短板工程优化与复测闭环。

---

## 2. 已落地的代码架构与当前仓库状态

```text
Python 批跑与评测器 (stock_eval_agent/eval_runner.py / run_stock.py)
  • 管理用例、断点续传、墙钟超时与轮次/调用硬预算、双轨日志聚合
        │  默认同进程调用 python_agent.py（保留 --engine pi 对照组）
        ▼
纯 Python 异步工具循环 (stock_eval_agent/python_agent.py)
  • 挂载 stock_analyst_sop.md，直连 DeepSeek Chat Completions（多轮回传 reasoning_content）
  • 同进程并发调用本地 Proxy，解除 Pi 20KB 硬编码截断，落盘 agent_events.jsonl
        │
        ▼
本地 Python 代理底座 (stock_eval_agent/proxy_mcp/server.py)
  • 对外统一 6 个只读工具：
    get_prices / get_financials / get_valuation / get_market_context / get_news / get_announcements
  • 内部路由：同花顺行情 + 东财公告/新闻/财报/板块 + AkShare（估值 datacenter-web、腾讯/新浪双基准指数，Wind 预留位）
  • 核心机制：as_of 时点截断与修订屏蔽 + 本地缓存 + 故障/冲突 Mock + 确定性预加工（MA/MACD/RSI14/BOLL20/量比/1·3·5 年估值分位/板块双基准）+ 紧凑表格视图 + 双轨留痕
```

### 已建成核心文件清单（`stock_eval_agent/`，本地 git 最新提交 `71a318c`，工作区干净，全套 `.venv/bin/pytest` **416 项全部通过**）
- **代理底座与提纯格式化**：`proxy_mcp/server.py`（6 只读工具统一入口，支持可配置 `max_response_bytes`：Python 引擎默认 `200_000` 字节熔断兜底、Pi stdio 默认 `18_000`、传 `0` 关闭）、`schemas.py`、`as_of_filter.py`（含 `get_valuation`、`get_market_context` 严格 PIT 交易日截断）、`enrichment.py`（`get_prices` 新增 MACD 12/26/9、Wilder RSI14、BOLL20、量比；`get_valuation` 确定性计算 1/3/5 年 PE-TTM 与 PB 历史分位及区间中位数；`get_market_context` 板块自适应双基准汇总；公告去 HTML 与套话、Python 引擎 `truncate_text=False` 正文零截断；财报保持默认每表 4 期）、`model_formatter.py`（面向模型的紧凑二维表/编号条目视图，完整覆盖 6 工具，`proxy_trace.jsonl` 仍保留完整结构化 JSON 供 `judge.py` 溯源）、`cache.py`、`mock_hooks.py`、`trace_logger.py`。
- **纯 Python 异步工具循环（方案 2）**：`python_agent.py`（基于已有 `httpx.AsyncClient` 零新增依赖直连 DeepSeek Chat Completions、完整采集并多轮回传 `reasoning_content`、同进程并发调 `Proxy`、彻底解除 Pi 20KB 硬编码截断，落盘 `agent_events.jsonl` 与 `proxy_trace.jsonl`）。
- **数据适配与路由**：`providers/router.py`、`hithink_provider.py`、`eastmoney_provider.py`（新增可选 `mx_index_block_finance_data` 行业板块补充，5s 超时不阻塞基准指数）、`akshare_provider.py`（新增 `stock_value_em` + `stock_zh_valuation_baidu` 回退的 PIT 估值拉取，以及 `index_zh_daily_tx` + `index_zh_daily_sina` 回退的大盘双基准拉取，避开东财 `push2` 限流）、`wind_provider.py`（预留）。
- **SOP、双引擎批跑器与单股入口**：`prompts/stock_analyst_sop.md`（**2,936 字符**，覆盖 6 工具与默认基线，零考纲术语，保持原有 4 段与 `2.1–2.4` 骨架）、`.pi/mcp.json`（同步暴露 6 工具）、`eval_runner.py` 与 `run_stock.py`（默认 `--engine python`，保留 `--engine pi` 对照组）。
- **自动化测试**：`tests/test_proxy_core.py`、`test_providers.py`、`test_enrichment.py`、`test_valuation.py`、`test_market_context.py`、`test_model_formatter.py`、`test_python_agent.py`、`test_sop_prompt.py`、`test_eval_runner.py`、`test_run_stock.py`、`verify_step1.py`、`verify_step2.py`。
- **运行凭证**：`stock_eval_agent/.env` 已配置 `DEEPSEEK_API_KEY`、`HITHINK_API_KEY`、`EASTMONEY_API_KEY` 并完成全链路实盘验证。

---

## 3. 实测结论与必须遵守的避坑点

1. **Pi 截断阈值与财报截断差异根因**：
   - Pi 对超长工具输出会在尾部截断（财报约 20.4k 字符，公告 14k–23k 字符也会触发约 10.5k–13.1k 截断）；`proxy_trace.jsonl` 仍完整保留原始回包用于溯源。
   - **重要机制发现**：`proxy_mcp/server.py` 的 `recent_financials()` 默认瘦身护栏（三表各留最新 4 期 = 12 条，压在 12.7k–17.8k 字符）**仅在 `request.limit is None` 时生效**。实测中两个 Pro（`pro_low`、`pro_off`）10/10 均不乱传 `limit`，因此 **财报截断率为 0/3**；两个 Flash（`flash_low`、`flash_off`）频繁显式传入 `limit=40`/`20` 绕过了默认瘦身，直接拉回 24k–51k 字符触发截断（财报截断率 2/3）并倒逼补查。
   - **待按需优化**：全部 12 篇的 `get_announcements` 均触发了 Pi 截断（12/12），后续可在代理层对公告正文做轻量瘦身或默认条数上限。
2. **4 模型 × 3 只代表性 A 股横向实测结论**（`600519.SH` 茅台 / `300750.SZ` 宁德时代 / `600036.SH` 招商银行，纯 `(symbol, as_of="2026-11-29")` 零剧透输入，`timeout=600s`，详见 [summary.md](./stock_eval_agent/logs/benchmark_4models_3stocks_20261130/summary.md) 与 [12 篇成稿目录](./stock_eval_agent/logs/benchmark_4models_3stocks_20261130/reports/)）：
   - **整体稳定性**：**12/12 全部正常完稿、全部 61 次工具调用均 `status=ok`（零失败、零超时、零 `empty`）**；12/12 自觉覆盖四类工具、完成非交易日对齐（`11-29` → `11-27`）、输出完整 `2.1–2.4` 骨架，并正确识别银行 89.9% 资产负债率为行业常态；此前旧 Flash 的 10 倍单位换算硬伤已在新版 SOP 下清零。
   - **`deepseek-flash --thinking low`（综合性价比最优）**：均耗时 **64.3s**、均成本 **\$0.0187**，跨行业细节挖掘极强（招行从公告挖出官方不良率 `0.94%` / 拨备 `389.39%` / NIM `1.82%` / 每股净资产 `46.87` 算准 PB `0.91x`，宁德逐季算出单季毛利率下行 `24.82%→23.15%→20.69%`）；主要短板是偶发传大 `limit` 导致财报截断。
   - **`deepseek-v4-pro --thinking low`（工具纪律最稳、行文最干净）**：均耗时 **191.1s**、均成本 **\$0.0837**、均调用仅 **4.7 次**；零财报截断、零抄数/算术错、零星期错乱、零内部独白泄露；仅招行开篇出现 1 处「估值处于较低区间」与正文「不作定性」的轻微前后矛盾。
   - **`deepseek-v4-pro --thinking off`（61.3s / \$0.0426）**：零财报截断但关掉思考后质量明显掉档（星期误判周六、`11-27` 写成“晚于研究参数”、把招行三档资本充足率全写成 `14.39%`、首行泄露内部独白）。
   - **`deepseek-flash --thinking off`（44.0s / \$0.0140）**：最快最便宜但事实精度不足（招行归母净利 `1,164.76亿` 抄错成 `1,163.76亿` 并引发开篇与正文单季数自相矛盾、星期误判、误造“三级资本充足率”）。
   - **给 `judge.py` 的直接校准启示**：`L1.5` 合规红线必须区分「模型自己推荐目标价」与「客观转述 UBS/摩根大通第三方观点或免责声明」，不可只用简单关键词正则。
3. **严格红线**：
   - `stock_analyst_sop.md` 禁止出现任何评测术语（`切口`、`Benchmark`、`评测`、`题设`、`探路题`、`加压`、`扰动`、`pass^3`、`L1`、`L2`、`L3`），已有单测锁死；
   - `TradingAgents-CN` 仅 `tradingagents/` 为 Apache-2.0，外层 `app/`、`core/` 为专有协议，坚持方法论抽离、零源码 `import`；
   - Codex CLI 固定使用 `-m gpt-6.2-sol -s workspace-write`（已在 [GEMINI.md](./GEMINI.md) 固化）；
   - 本地环境：Node `25.2.1`、Pi CLI `1.6.0`、项目 venv Python `3.12.11`（`stock_eval_agent/.venv/`）、系统 `python3` 为 `3.9.6`、AkShare `1.20.70`。

---

## 4. 当前进度与下一步执行路线

### 已完成里程碑
- [x] 双框架（`TradingAgents-CN` + `PiAgent`）只读代码审计与架构拍板
- [x] **Step 1**：搭建独立目录 `stock_eval_agent/`、四工具 stdio 代理 MCP、`as_of` 截断、本地缓存、Mock 钩子、双轨留痕与实查验收
- [x] **Step 2**：实现批跑调度器 `eval_runner.py`（断点续传、超时与硬预算），验证思考模式与异常重试闭合
- [x] **Step 2.5（能力加固与范式定稿）**：落地行情日期对齐/均线预计算、财报数值体检/修订屏蔽、回包防截断瘦身、SOP 极简默认研究范式（2,700 字符），定稿 Benchmark 方案（本地基线提交 `c2200c6`）
- [x] **Step 3.1（接口对齐、Bug 修复与 4 模型 × 3 股稳定性验收）**：修复 `get_financials` 按 `REPORT_DATE` 过滤（`c82cca2`）、新增支持默认北京时间的 `run_stock.py`（`d5bb5c0`）、对齐 TradingAgents-CN 纯 `(symbol, as_of)` 输入契约（`f99b912`，218 项单测全绿），完成 `pro_low`/`pro_off`/`flash_low`/`flash_off` × 茅台/宁德/招行共 12 篇端到端对比实测（12/12 完稿）
- [x] **Step 3.1.5（方案 2 + 方案 4：纯 Python 异步循环与 200KB 破限升级）**：完成公告去套话与正文不截断、面向模型的紧凑表格视图（三表 4 期压缩 38%–45%）、`python_agent.py` 同进程直连 `Proxy` 与 `200KB` 熔断兜底、以及 `eval_runner.py` / `run_stock.py` 双引擎接入（默认 `--engine python`，保留 `--engine pi`），提交 `6285a12`，全套单测 331 项全绿；实盘验证茅台（57.2s / 4 调用 / \$0.0193）与招行（140.5s / 7 调用 / \$0.0221）均 **0 截断**
- [x] **Step 3.1.6（参照 TradingAgents-CN 的 6 工具扩展与实盘验收）**：完成 `get_prices` 技术指标扩展（MACD/RSI14/BOLL20/量比）、新增第 5 工具 `get_valuation`（PIT 估值快照 + 1/3/5 年 PE/PB 历史分位）、新增第 6 工具 `get_market_context`（板块匹配双基准指数 + 可选东财行业板块补充）、同步 `.pi/mcp.json` 与 `stock_analyst_sop.md`（2,936 字符），本地提交 `71a318c`，全套 `.venv/bin/pytest` **416 项全绿**；Python 引擎（`deepseek-flash --thinking low`，`as_of=2026-11-29`）实盘验收招行（[report.md](./stock_eval_agent/logs/verify_6tools_20261201/runs/8b3c87fb822c4c6a95ecff0db022b7af/report.md)，81.8s / 6 调用 / 2 轮 / 0 截断 / \$0.0197）与茅台（[report.md](./stock_eval_agent/logs/verify_6tools_20261201/runs/2a74d72cd1ff4bb5886390363013bb2e/report.md)，96.5s / 7 调用 / 3 轮 / 0 截断 / \$0.0268），两篇均 6/6 工具完整覆盖、PIT 精准对齐 `2026-11-27`、技术指标/相对强弱/估值历史分位完整落地

### 【当前待执行】Step 3.2–3.4：L1/L2 混合裁判 → 标的池扩充 → VM 摸底
1. **搭建 `judge.py` 与 `report.py`（直接用刚产出的 12 篇跨行业样本 + 旧 Flash 报告校准）**：实现规则脚本核验（L1.1–L1.5 + 效率面板，注意 L1.5 区分第三方研报转述/免责声明）与原子化二元 Checklist 裁判（L1.6 + L2.1–L2.4，动态读取缓存与 `proxy_trace.jsonl` 生成真值），验证能稳定检出 `flash_off` 招行抄错数/前后矛盾、`pro_off` 资本充足率串行及 `pro_low` 轻微估值定性矛盾。
2. **（可选工程微调）解决 `get_announcements` 12/12 截断**：评估是否在代理层对公告正文做轻量摘要/上限保护（同时保持 `get_financials` 的 `limit` 护栏差异作为评测观测项或统一封顶）。
3. **构建防背题测试集（扩至 20–30 只最新财报季 A 股）**：覆盖非交易日、三季报单季推算、亏损/快报修正与重大公告，叠加代理层多源冲突与接口异常 Mock 扩充至 **60–90 篇完整研报**。
4. **并行确认公司 VM 环境**：核验 Node.js ≥ `22.19.0`、Pi `1.6.0`、Python 依赖与远端模型/MCP 连通性。

### Step 4：全量对照评测、校准与优化闭环
- 跑完旧版直连 Baseline vs 架构 A（及不同模型/思考模式）的全量对照评测；
- 随机抽 15–30 篇做人工盲标对齐（Cohen's Kappa > 0.80），并抽 5–10 只代表股跑 `pass^3` 局部稳定性抽检；
- 依据四类错因定位 Top 1 短板实施工程优化（如金额单位换算下沉、单季自动预计算或架构 B 局部预取）并复测验证，输出最终结项答辩材料。

---

## 5. 项目文档快速索引（新对话查阅指南）

| 文档 | 定位与查阅时机 |
| --- | --- |
| [agent.md](./agent.md) | **本文档**：总控交接入口，记录最新架构定稿、代码进度、踩坑与下一步行动 |
| [GEMINI.md](./GEMINI.md) | 协作分工规则（`.md` 由 Gemini 写，代码/单测由 Codex 写）与本机 Codex CLI 命令规范 |
| [李冠良实习项目设计-2.md](./李冠良实习项目设计-2.md) | Benchmark 顶层设计方案（L1/L2 细表、核心取舍、L2 动态真值、Kappa 校准与四层复用） |
| [benchmark设计.md](./benchmark设计.md) | Benchmark 细化评估标准（含「数值使用正确性双轨核查」与「工具调用合理性三维度四步汇报逻辑」定稿） |
| [个股分析Agent搭建.md](./个股分析Agent搭建.md) | 面向汇报的 Agent 建设进展文档（含 5 项开源金融 Agent GitHub 对比表与默认范式说明） |
| [金融Agent搭建与执行记录.md](./金融Agent搭建与执行记录.md) | 工程实现细节台账、常用运行命令与 13 条问题排查记录 |
| [实习决策与思考复盘日志.md](./实习决策与思考复盘日志.md) | 11/24–11/27 逐日完整决策链（调研依据、取舍理由、执行动作与产出链接） |
| [实习周报_2026-11-27.md](./实习周报_2026-11-27.md) | 11/27 精简分点周报 |
| [PiAgent 执行引擎只读审计.md](<./PiAgent 执行引擎只读审计.md>) / [TradingAgents-CN 单 Agent 抽离审计.md](<./TradingAgents-CN 单 Agent 抽离审计.md>) | 前置只读代码审计基线档案 |
