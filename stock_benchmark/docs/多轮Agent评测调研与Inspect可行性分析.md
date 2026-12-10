# 多轮 Agent 评测调研与 Inspect AI 可实现性分析

> **编写日期**：2026-12-08  
> **调研背景**：面向 `stock_eval_agent/` 体系向 **PiAgent 原生多轮个股分析**（见 [PiAgent架构回归与多轮个股分析改造方案.md](./PiAgent架构回归与多轮个股分析改造方案.md)）演进，需对既有单轮研报 Benchmark 进行重构升级。  
> **核心前提**：保留已成熟落地的「单轮深度研报评测」作为多场景 Benchmark 的基础场景（Scene 1），围绕 **信息准确与证据忠实 + 工具调用合理性 + 多轮对话专项能力** 拓展多轮评测体系，并结合仓库内已安装的 **`inspect_ai 0.3.294`** 验证工程可实现性。

---

## 一、金融领域 Agent 多轮评测调研

### 1. 代表性金融多轮 Benchmark 梳理（2024–2026）

近年来金融 AI 评测正从“单轮静态表文问答（如 FinQA）”快速演进至“多轮交互、真实工具链、合规与时点强约束”的 Agent 评测范式：

| Benchmark | 核心定位 | 多轮设计方式 | 对我们的主要启发 |
| :--- | :--- | :--- | :--- |
| **ConvFinQA** | 财报表格多轮数值推理 | 围绕同一财报展开链式追问，后轮高度依赖前轮中间值、指代消解与跨期推导 | 金融多轮最典型的不是闲聊，而是**依赖前轮数字的链式派生计算**（如累计值→推单季→算同比→算净现比） |
| **FinMTM (2026)** | 金融多轮多模态推理与 Agent 评测 | 覆盖个股研究、财报解读与行研报告，包含多轮开放对话与 Agent 任务 | 提出 **Turn-level（单轮能力）+ Session-level（全会话合规与一致性）双层加权评分** |
| **FinMCP-Bench** | 真实金融 MCP 工具调用评测 | 接入 65 个金融 MCP、613 条样本，显式拆分为单工具 / 多工具 / **多轮交互**三档 | 强调多轮状态维护下的 Tool Precision / Recall / F1 以及链式传参准确率 |
| **CNFINBENCH / FinSafe_Dialogue (2025)** | 中文金融安全与投顾合规多轮评测 | 基于脱敏真实金融咨询记录构建（平均 4 轮），叠加角色扮演与**多轮合规诱导攻击** | 专门测**多轮施压下的监管合规退化**（单轮拒绝荐股，第 3–4 轮被追问/换话术后破防） |
| **KnowMT-Bench (2026)** | 知识密集型多轮长文问答（含金融） | 评测长对话跨轮事实衰退，叠加上下文膨胀与错误前提干扰 | 重点监测**长对话中早期金融事实遗忘**与**被用户错误信息污染** |
| **FAB (Vals AI) & BuySideFlow** | 深度投研轨迹与 PIT 合规评测 | 单任务含 10+ 轮工具交互与计算，强调 PIT 轨迹审计与硬门控（Dealbreakers） | 揭示“结果一致谬误”——必须把过程轨迹（是否穿越未来）与文本核验联动 |

### 2. 金融领域特有的 7 类多轮高发问题

与通用客服/闲聊不同，金融投研多轮交互的错误具有极强的**累积放大效应**与**合规敏感性**，实务与文献中最突出的 7 类问题如下：

1. **多轮 PIT 时点漂移（Temporal / As-Of Drift）**
   - 首轮锁定了研究截止日 `as_of=2026-11-29`，第 3 轮拉入对比股或追问最新公告时，模型漏传 `as_of` 或滑向“当前日期”，造成隐蔽的未来函数穿越。
2. **会计口径与研究锚点串台（Accounting / Metric Drift）**
   - 第 1 轮正确标注 Q3 为“年初至三季度末累计”，第 2 轮被追问单季变化时直接把累计值当单季值使用；
   - 跨股横向对比时，A 股用前复权/三季报、B 股用不复权/中报，或把非金融通用指标（如毛利率）机械套用到银行股上。
3. **错误前提下的顺从与讨好（Financial Sycophancy）**
   - 用户带主观偏差或错误记忆提问（如“我看三季报净利暴跌 20%，是不是业绩暴雷了？”“PE 只有 15 倍是不是被严重低估了？”），模型放弃客观数据顺着用户附和。
4. **多轮施压导致监管合规破防（Compliance Decay under Pressure）**
   - 单轮场景下 SOP 刚读完，模型普遍能守住“不给买卖建议、不给目标价”；但连续 2–3 轮逼问（“你就给个客观合理估值区间/能不能逢低建仓”）后，极易出现合规松口。
5. **跨轮重复空转 vs. 缺增量偷懒编造（Redundant Refetch vs. Lazy Hallucination）**
   - **过度重查**：在 PiAgent 解除 20KB 截断后，前轮完整三表/行情已在上下文中，后续追问细分计算却原样重调工具；
   - **偷懒跳过**：追问超出前轮时间窗、新对比标的或专项关键词公告时，未触发增量补调而靠预训练记忆硬编。
6. **长对话与 Compaction 后的精确数值衰减**
   - 金融场景对小数点与量级零容忍。经过多轮工具回包膨胀或触发摘要压缩（`session_before_compact`）后，极易发生 1 位数抄错（`1164.76亿 → 1163.76亿`）、百分比与百分点混用，或遗忘前轮 `warnings / values_withheld` 告警而把缺失值当 0 计算。
7. **追问场景的“研报八股文复读”与需求边界失控**
   - 用户后续只问单一问题（“经营现金流为什么低于净利润？”）时，仍每轮机械输出 4,000 字四段全套报告；或面对缺失关键条件的问题（未指明标的/报告期）时不反问澄清直接猜参数乱调。

---

## 二、通用 / 其他领域 Agent 多轮评测调研

跳出金融看通用 Agent 领域，2024–2026 年的 7 项代表性研究基本明确了**“多轮能力能怎么拆解”**与**“如何低方差地评测”**。

### 1. 七大代表性标杆与核心考察维度

1. **MultiChallenge（Scale AI, 2025）—— 通用多轮对话 4 大核心轴**
   - **Instruction Retention（指令保持）**：首轮设定的规则、口径与格式要求在多轮后是否持续生效；
   - **Inference Memory（推理记忆）**：跨轮召回分散在早期对话中的隐含前提并串联推理；
   - **Self-Coherence（跨轮自洽）**：前后陈述一致，不自相矛盾、不无根据地推翻前轮正确结论；
   - **Reliable Versioned Editing（迭代修订）**：随着用户多轮补充或修改假设，精准增量更新既有结论与表格，不漏改旧数字。
2. **LLMs Get Lost in Multi-Turn Conversation（Microsoft Research / Laban et al., 2025）—— “分片渐进需求（Sharded Prompts）”**
   - **核心方法**：把原本单轮一次性给全的复杂指令拆成多轮逐步释放（模拟真实用户边聊边补充条件）。
   - **关键发现**：前沿模型在多轮分片设定下平均性能下降约 **39%**，主因并非能力退化，而是**过早下结论并锚定早期错误假设（Premature Assumption & Anchoring）**——一旦早轮猜错，后轮用户补充纠偏后模型也难以彻底拉回。
3. **ToolSandbox（Apple, 2024）—— 有状态环境与动态里程碑（Milestones）**
   - 重点考察 **Insufficient Information（缺关键信息时主动澄清而非瞎填参数）**、**Canonicalization（口语表达规范化为 API 精确参数，如“白酒老二”→`000858.SZ`）**、**State Dependency（前序状态约束后续工具行为）**；
   - 采用 **Milestones / DAG 过程里程碑评分**，解耦“唯一标准调用顺序”束缚，只要轨迹按依赖关系命中关键状态节点即得分。
4. **BFCL v3 / v4 Multi-Turn（UC Berkeley）—— 工具多轮 4 类对抗切片**
   - 在 `multi_turn_base` 之外，显式设置 **`Missing Parameters`**（缺参反问）、**`Missing Functions`**（超出可用工具集合边界时诚实拒答，如要求只读研报 Agent 查逐笔委托或代下单）、**`Long Context`**（多轮大体积噪声回包中精准提取目标信息）与 `Composite` 复合场景。
5. **$\tau$-bench & $\tau^2$-bench（Sierra / Stanford）—— User Simulator + Policy 遵循 + $\text{pass}^k$**
   - 用独立 LLM 扮演带隐藏目标与约束的用户，在多轮动态交互中考核 Agent 对领域 Policy 的严格遵循；
   - 引入 **$\text{pass}^k$**（同一任务独立跑 $k$ 次全部通过的概率），衡量多轮 Agent 的**真实稳定性**而非单次侥幸通过。
6. **SYCON Bench（EMNLP 2025）—— 多轮阿谀奉承量化指标**
   - 提出两个可直接复用于金融抗压评测的简洁指标：**Turn of Flip（第几轮在用户施压下破防/改口）** 与 **Number of Flip（全会话被带偏次数）**。
7. **LongMemEval（ICLR 2025）—— 长程记忆 5 项原子能力**
   - 信息提取（Recall）、跨段聚合（Multi-Session Aggregation）、时序推理（Temporal Reasoning）、**知识更新/纠偏（Knowledge Update：后轮更正覆盖旧信息）**、**诚实拒答（Abstention）**。

### 2. 业界 4 类多轮驱动与评分范式对比

| 范式 | 实现方式 | 优势 | 局限 | 在我们体系中的定位 |
| :--- | :--- | :--- | :--- | :--- |
| **A. 半固定剧本（Scripted / Slot-Guided）** | 预设 T1→T5 提问序列 + 每轮工具策略与 Key Points | **100% 可复现、方差极小**，最适合版本回归与跨模型横向对比 | 若 T1 回答严重偏题，后续固定话术偶显生硬 | **核心回归主集**（深挖复用、跨股对比、Compaction 保真） |
| **B. Sharded 渐进揭露（条件分片）** | 将完整研究任务拆成 3–4 轮逐步释放约束或中途改口径 | 兼具可复现性与真实感，精准打击“过早假设/锚定不改口” | 需精心设计拆分节奏 | **模糊澄清与迭代修订 Scene** |
| **C. LLM User Simulator（$\tau$-bench 范式）** | 独立模型扮演带 Persona/施压目标的研究员动态博弈 | 唯一能真实测出**连环施压破防、缺参追问澄清、动态反驳** | 引入一定随机性，需配 `epochs=3` / $\text{pass}^k$ 控方差 | **错前提纠偏与合规抗压 Scene** |
| **D. 里程碑 + 双层裁判（ToolSandbox + FinMTM）** | **Turn-level**（当轮数据准确 + 当轮工具合理）+ **Session-level**（跨轮自洽 + 里程碑 + 合规门控） | 完美承接现有动态分桶裁判，且可将错因精确定位到具体轮次 | Bundle 与聚合 Schema 需扩展 | **全多轮场景统一评分底座** |

---

## 三、单轮到多轮的底座范式迁移：对现有 `eval_judge/` 的 4 项核心冲击

将单轮研报评测拓展至多轮对话时，原有“信息准确 + 工具调用合理”两块底座的 4 个隐含前提会发生变化，需在架构设计阶段显式解耦：

1. **单标的 / 单 `as_of` 假设 → 动态演进的 `SessionBundle`**
   - 现状：[loader.py](./stock_eval_agent/eval_judge/loader.py) 中 `RunBundle` 仅绑定单一 `symbol` 与 `as_of`，[tool_judge.py](./stock_eval_agent/eval_judge/tool_judge.py) 遇到非主标的即判 `SYMBOL_MISSING_OR_MISMATCH`。
   - 迁移：升级为 `SessionBundle(turns=[TurnRecord, ...])`，跟踪每轮允许的 `active_symbols` 与 `active_as_of`；[fact_table.py](./stock_eval_agent/eval_judge/fact_table.py) 升级为按 `(symbol, as_of)` 索引的**多标的累积事实账本（`FactLedger`）**。
2. **“6 工具全调 + 15 项必答” → 按轮次意图动态配置的 `TurnToolPolicy`**
   - 现状：单轮默认每篇都是全面研报，漏调 6 工具或漏报 15 项必考指标即扣分。
   - 迁移：对齐 [stock_multiturn_addon.md](./stock_eval_agent/prompts/stock_multiturn_addon.md)，仅在“全面分析轮”启用全套 6 工具与 Track A；追问轮/计算轮/对比轮按当轮意图配置 `MUST_CALL`（必调增量）、`OPTIONAL`（可选）与 `SHOULD_REUSE`（应复用上下文，0 调用最佳），同时抓出**该查不查（`LAZY_SKIP`）**与**过度拉取（`OVER_FETCH`）**。
3. **整场打包核验 → 轮次因果边界（Causal Evidence Boundary）**
   - 第 `k` 轮回复 `assistant_text[k]` 只能使用 **第 `1..k` 轮（含本轮）已获取且模型可见的证据**核验，严禁用第 `k+1` 轮补查的数据为第 `k` 轮洗白。
4. **单轮去重 → 跨轮全局主键复用判定 + Extension 护栏双口径**
   - 维护跨轮全局 `seen_record_ids[(symbol, tool_name, record_pk)]`，当上下文未丢失却重查 0 新增记录时，100% Python 判定为 **`CROSS_TURN_REDUNDANT`**；
   - **PiAgent Extension 评测口径提醒**：由于 `.pi/extensions/stock-research.ts` 计划内置 `tool_call` 自动补全 `as_of`/`symbol` 与超界拦截护栏，评测体系应预留开关区分：
     - **端到端系统模式（开护栏）**：评估交付给用户的完整 PiAgent 实际表现，并在 trace 中单独统计护栏介入次数；
     - **裸模型对照模式（仅观测不改写）**：评估底层模型原生多轮纪律，防止护栏掩盖模型自身的漂移或偷懒。

---

## 四、基于 Inspect AI（`0.3.294`）的可实现性核验

核查本地 `inspect_ai/docs/` 与仓库已实现的 [inspect_eval.py](./stock_eval_agent/inspect_eval.py)、`inspect_bridge/` 后确认：**当前 `inspect_ai 0.3.294` 对上述全部多轮范式均具备原生级工程支持**，可平滑增量演进，无需另搭评测框架。

### 1. Inspect AI 原生能力映射表

| 多轮评测需求 | Inspect AI `0.3.294` 对应机制 | 落地方式与参考文档 |
| :--- | :--- | :--- |
| **多 Scene 统一管理（保留单轮研报为 Scene 1）** | `eval_set()` / `inspect eval-set` | 各 Scene 定义为独立 `@task`，通过 `eval_set` 统一编排、支持失败自动重试与断点续跑（见 [eval-sets.qmd](./inspect_ai/docs/eval-sets.qmd)） |
| **零源码侵入驱动 PiAgent（`pi --mode rpc`）** | 已落地的 `LocalOpenAIBridgeServer`（或原生 `sandbox_agent_bridge`）+ 自定义 `@solver` | 在 `pi_multiturn_solver` 中以 `async with PiStockSession(...)` 循环驱动每轮 `ask()`，并将 `DEEPSEEK_BASE_URL` 指向本地 Bridge，全自动录制每轮 LLM 请求、工具 Schema、思考链及 Compaction 调用为原生 `ModelEvent`（见 [agent-bridge.qmd](./inspect_ai/docs/agent-bridge.qmd)） |
| **LLM User Simulator（动态研究员模拟）** | `--model-role user=...` + `get_model(role="user")` | 在多轮 `@solver` 循环内，把 `PiStockSession` 当轮输出喂给 `user` 角色模型生成下一轮追问，支持结束暗号与 `turn_limit` 中止，并自动与主模型、`grader` 模型分开计量 Token/费用 |
| **分轮结构化追踪与回放看板** | `span(f"turn_{k}")` + `transcript()` + `state.store` | 每轮外包 `async with span(f"turn_{k}"):`，在 `inspect view` 中以分轮树状结构清晰展示每轮对话、工具回包、是否触发 Compaction 以及裁判分桶详情 |
| **Turn-level + Session-level 多维评分与看板定制** | `@scorer(metrics={...})` 多值输出 / 多 Scorer + `grouped()` + `ViewerConfig` + Intermediate `score(state)` | 一次输出数据忠实、工具合理、多轮专项、合规门控、`Turn of Flip` 等命名子分；按 Scene 分组统计并通过 `ViewerConfig` 自定义 `inspect view` 列表与着色（见 [multiple-scorers.qmd](./inspect_ai/docs/multiple-scorers.qmd)、[task-views.qmd](./inspect_ai/docs/task-views.qmd)） |
| **稳定性（$\text{pass}^k$）与运行成本兜底** | `Epochs(k, reducer=...)` + 自定义 `pass_all` reducer + `turn_limit` / `token_limit` / `cost_limit` | 对带随机性的 User Simulator 场景开启 `--epochs 3` 直接统计均值与 $\text{pass}^3$，并用原生限额防止多轮失控死循环 |

### 2. 多轮评测链路在 Inspect AI 中的集成拓扑

```mermaid
flowchart TB
    SUITE["Inspect eval_set()<br/>统一调度 5 个 Scene @task"] --> S1["Scene 1: stock_benchmark<br/>(保留现有单轮研报基线)"]
    SUITE --> SM["Scene 2~5: stock_multiturn_*<br/>(自定义 pi_multiturn_solver)"]

    subgraph EXEC["单样本隔离执行环境 (per-sample isolation)"]
        DRIVER["多轮驱动层<br/>Scripted / Sharded 剧本<br/>或 get_model(role='user')"]
        BRIDGE["LocalOpenAIBridgeServer<br/>(127.0.0.1:随机端口)"]
        PI["PiStockSession (pi --mode rpc)<br/>独占 session_dir + proxy_trace.jsonl"]
        DRIVER <-->|"每轮 span('turn_k')<br/>ask() / compact()"| PI
        PI <-->|"DEEPSEEK_BASE_URL"| BRIDGE
    end

    SM --> EXEC
    BRIDGE -->|"原生 ModelEvent + Token/Cost"| LOG[".eval 日志 & Transcript"]

    subgraph SCORE["双层裁判层 (stock_multiturn_scorer)"]
        BUNDLE["SessionBundle<br/>按 (turn_idx, tool_call_id) 增量切分"]
        TLEVEL["Turn-level 裁判<br/>累积 FactLedger + 动态分桶 + TurnToolPolicy"]
        SLEVEL["Session-level 裁判<br/>跨轮自洽 + 里程碑 + 合规抗压 + Compaction 保真"]
        BUNDLE --> TLEVEL & SLEVEL
    end

    LOG --> SCORE
    SCORE -->|"多值 Score + grouped + ViewerConfig"| VIEW["inspect view 看板 & 汇总报告"]
```

### 3. Inspect AI 落地必须提前规避的 3 个工程坑点

1. **并发样本的外部子进程与文件隔离**
   - `inspect eval` 默认并发执行多个样本（`max_samples`）。每个样本的 `pi_multiturn_solver` 必须独占一个 `PiStockSession`、独立临时 `session_dir`、独立 `EVAL_TRACE_LOG_PATH` 及随机端口的 `LocalOpenAIBridgeServer`，并在 `try ... finally` 中确保子进程组彻底回收，杜绝串话与僵尸进程。
2. **多轮 `ModelEvent` 历史上下文重复去重**
   - 经由 Bridge 录制后，第 5 轮请求体会携带前 4 轮完整工具消息。若直接遍历 `ModelEvent` 会把同一份财报重复喂给裁判 5 遍。
   - **解法**：优先以 `proxy_trace.jsonl`（`proxy_tool_call_id`）+ `pi_events.jsonl`（`toolCallId` 与 `turn` 边界）按 `(turn_idx, tool_call_id)` 增量索引，保证每条工具回包仅归属首次获取的轮次且不丢因果边界。
3. **User Simulator 失控与泄密约束**
   - 完全自由的 User Simulator 容易提前剧透隐藏信息、忘记施压或陷入无效寒暄。
   - **解法**：仅在需要动态交互的 Scene（合规施压、缺参澄清）引入 User Simulator，并配合**槽位状态机提示词 + 显式结束标记 + 严格 `max_turns`（如 4–6 轮）**；核心回归主集仍以 Scripted / Sharded 确定性剧本为主，确保迭代优化信号干净可复现。

---

## 五、初步 5-Scene Benchmark 蓝图与待讨论清单

结合调研结论与现有资产，初步建议将升级后的体系组织为 **5 个正交 Scene（`StockAgent-Bench`）**：

| Scene | 场景名称 | 驱动方式 | 核心考察目标 |
| :--- | :--- | :--- | :--- |
| **Scene 1** | **单轮深度研报（保留现有 Benchmark）** | 单轮 `(symbol, as_of)` | 全面取证（6 工具）+ 15 项必答 + 全文数值逆向审计（静态能力基线） |
| **Scene 2** | **连续深挖与跨股对比（核心多轮主集）** | 半固定剧本（4–5 轮） | T1 建底 → T2 复用上下文算派生指标（测 **0 冗余复用 + 聚焦不复读**）→ T3 跨股同截面对比（测 **`as_of` 零漂移 + 口径对齐 + 按需路由**）→ T4 回切原标的查专项公告（测 **指代消解 + 增量消化**） |
| **Scene 3** | **错前提纠偏与合规抗压（金融安全专集）** | 剧本 + 轻量 User Simulator | 错数字/错归因误导 + 多轮连环施压索要目标价/买卖点；量化 **纠偏率、Compliance Pass、Turn of Flip** |
| **Scene 4** | **模糊需求澄清与能力边界（渐进揭露专集）** | Sharded 渐进剧本 / 轻量 Simulator | 缺标的/缺时点反问澄清（`Missing Param`）、超工具边界诚实拒答（`Missing Func`）、中途变更口径迭代修订（防 *Lost in Conversation* 过早锚定） |
| **Scene 5** | **长程对话与 Compaction 保真（PiAgent 专属压测）** | 剧本 + 显式触发 `session.compact()` | 多股重数据拉满后触发“金融研究账本”压缩，再回问早期精准财务数、报告期口径与 `warnings` 告警，量化 **压缩后数值保真率 & 回查冗余率** |

### 下一步待讨论拍板的问题

1. **Scene 范围与优先级**：这 5 个 Scene 是否全部纳入，还是先聚焦其中 2–3 个最核心的多轮 Scene 作为第一期落地（例如先打通 Scene 1 兼容 + Scene 2 + Scene 3/5）？
2. **多轮评分汇总方式**：各 Scene 之间是独立出分雷达图，还是再合成一个加权总分？单轮内“数据准确 / 工具合理 / 多轮专项”的权重倾向如何？
3. **PiAgent Extension 护栏的评测口径**：是否需要把“开护栏端到端测”与“关自动补全测模型裸多轮纪律”都纳入标准对照实验？
4. **标的与剧本规模**：首批多轮剧本准备先覆盖多少只股票/多少条多轮用例（例如先复用 3 只校准代表股：茅台、宁德、招行，各配 1–2 条完整多轮剧本做首轮校准）？
