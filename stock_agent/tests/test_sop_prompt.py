import json
import re
from pathlib import Path

import pytest
import yaml


PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "stock_analyst_sop.md"
MULTITURN_ADDON_PATH = PROMPT_PATH.with_name("stock_multiturn_addon.md")
CHAT_SYSTEM_PROMPT_PATH = PROMPT_PATH.with_name("stock_chat_system.md")
PI_SETTINGS_PATH = Path(__file__).resolve().parents[1] / ".pi" / "settings.json"
REPORT_SKILL_PATH = PI_SETTINGS_PATH.parent / "skills" / "comprehensive-stock-report" / "SKILL.md"
REPORT_SECTIONS = [
    ("1", "核心结论"),
    ("2", "核心依据与数据明细"),
    ("3", "分歧、局限与失效条件"),
    ("4", "后续观察点"),
]
REPORT_SUBSECTIONS = [
    ("2.1", "财务与盈利质量"),
    ("2.2", "行情与量价趋势"),
    ("2.3", "重要公告、治理与新闻线索"),
    ("2.4", "估值与市场预期"),
]


@pytest.fixture(scope="module")
def sop_prompt():
    assert PROMPT_PATH.is_file(), f"投研 SOP 文件缺失：{PROMPT_PATH}"
    return PROMPT_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def multiturn_addon():
    assert MULTITURN_ADDON_PATH.is_file(), f"多轮投研补充规范文件缺失：{MULTITURN_ADDON_PATH}"
    return MULTITURN_ADDON_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def chat_system_prompt():
    assert CHAT_SYSTEM_PROMPT_PATH.is_file(), f"投研对话规范文件缺失：{CHAT_SYSTEM_PROMPT_PATH}"
    return CHAT_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def report_skill():
    assert REPORT_SKILL_PATH.is_file(), f"综合个股研报技能文件缺失：{REPORT_SKILL_PATH}"
    return REPORT_SKILL_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def pi_settings():
    assert PI_SETTINGS_PATH.is_file(), f"PiAgent 配置文件缺失：{PI_SETTINGS_PATH}"
    return json.loads(PI_SETTINGS_PATH.read_text(encoding="utf-8"))


def test_sop_prompt_length(sop_prompt):
    assert 1800 <= len(sop_prompt) <= 3200


def test_sop_prompt_uses_six_proxy_tools(sop_prompt):
    assert set(re.findall(r"\bmcp__[A-Za-z0-9_]+\b", sop_prompt)) == {
        "mcp__stock_eval_proxy__get_prices",
        "mcp__stock_eval_proxy__get_financials",
        "mcp__stock_eval_proxy__get_valuation",
        "mcp__stock_eval_proxy__get_market_context",
        "mcp__stock_eval_proxy__get_news",
        "mcp__stock_eval_proxy__get_announcements",
    }


@pytest.mark.parametrize(
    "required",
    [
        pytest.param(
            ("A 股个股研究员", "用中文客观中性", "区分事实、推断与不确定性",
             "禁止编造数字、日期、公告或引文", "禁止给出买入、卖出、持有、加减仓",
             "目标价、止盈止损、支撑阻力位、仓位、交易时机或执行计划", "乐观 / 审慎 / 中性"),
            id="research_compliance",
        ),
        pytest.param(
            ("按需激活维度", "只调用回答当前问题所需的工具", "只展开相关分析",
             "每次调用显式传入 `symbol` 和统一的研究截止时间 `as_of`",
             "ISO 格式", "北京时间当日结束", "带时区的时间戳",
             "`start_date` 和 `end_date` 只限定查询窗，不代替 `as_of`",
             "排除截止时间之后或无法核实可见时间的数据",
             "复用已有结果", "仅在有明确增量时补查", "超时且影响结论时最多重试一次"),
            id="cutoff_and_call_budget",
        ),
        pytest.param(
            ("综合个股研究在未显式指定参数时，默认按统一基线取数", "显式指定时覆盖默认",
             "行情查截至 `as_of` 近 3 个月且固定前复权（`qfq`）", "大盘基准查同窗近 3 个月",
             "财报查三表近 4–5 个可比报告期", "估值不传过窄起止日以获取完整 1/3/5 年历史分位",
             "公告查近 6 个月", "新闻查近 1 个月",
             "避免传入过大 `limit` 导致回包截断"),
            id="comprehensive_research_data_baseline",
        ),
        pytest.param(
            ("`status`", "`records`", "`warnings`", "摘要或质量标记",
             "`timeout`", "`empty`", "`unavailable`", "`error`", "`values_withheld=true`",
             "截断", "如实说明缺失及其影响", "空回包不代表未发生", "缺失值不按零处理",
             "禁止引用、猜测或反推被屏蔽数值", "`conflict` 时先核对口径和披露版本"),
            id="tool_data_gaps",
        ),
        pytest.param(
            ("实际最新交易日", "以实际交易日为准并说明", "同一复权口径", "`none`", "`qfq`", "`hfq`",
             "优先引用工具端已计算的指标与结论", "比较大小或排序前核对原值",
             "不做长时序外推", "均线排列与斜率方向分开描述", "信号分化", "避免站稳、有效突破"),
            id="market_and_technical_analysis",
        ),
        pytest.param(
            ("利润表和现金流量表的 Q2/Q3/Q4 默认为年初至报告期末累计值（`cumulative`）",
             "禁止直接当作单季值（`single_quarter`）比较或将四季相加",
             "同一会计年度、同口径可比的相邻累计值相减", "注明输入与公式",
             "ROE、净利率等默认为报告期快照", "归母净利润与扣非归母净利润",
             "来源、报告期、披露时间、修订时间与单位"),
            id="financial_reporting_basis",
        ),
        pytest.param(
            ("按行业特征选择", "盈利质量", "经营现金流与净利润的匹配度", "偿债能力与资本结构",
             "不将不适用的通用指标机械列为风险", "绝对估值、同行相对估值、历史分位和市场隐含预期",
             "快照日期", "数据回退"),
            id="industry_and_valuation_analysis",
        ),
        pytest.param(
            ("涨跌停板限制影响流动性", "T+1", "ST 股票", "主板、创业板、科创板和北交所",
             "定期报告按披露窗口发布", "临时公告随事项进展披露"),
            id="market_rules",
        ),
        pytest.param(
            ("同源转载或跟进合并为一条核心事件", "不重复累加权重",
             "缺少正文细节时，不补猜金额、业绩或监管结论", "列明来源及发布或披露时间",
             "正式公告、定期报告优先于媒体报道和传闻", "无法判定则保留分歧"),
            id="news_and_disclosure_evidence",
        ),
        pytest.param(
            ("缺失关键条件", "错误前提", "先核验工具原文并客观纠偏",
             "简短追问并仅回答已核验部分", "对正面支撑和反面风险做等权平衡分析",
             "写明共识与分歧根源", "结合反证，不断言单一因果"),
            id="false_premises_and_synthesis",
        ),
        pytest.param(
            ("交稿前复核：第 1 段核心结论中的数值、单位、统计口径与估值定性",
             "必须与正文及局限说明完全一致，不得前后矛盾"),
            id="pre_delivery_consistency_review",
        ),
    ],
)
def test_sop_prompt_covers_required_rules(sop_prompt, required):
    missing = [rule for rule in required if rule not in sop_prompt]
    assert not missing, f"投研 SOP 缺少关键约束：{missing}"


def test_sop_prompt_answer_sections_are_ordered(sop_prompt):
    answer_format = sop_prompt.split("## 回答结构", maxsplit=1)[1]
    headings = re.findall(r"^(\d+)\. \*\*(.+?)\*\*", answer_format, flags=re.MULTILINE)
    assert headings == REPORT_SECTIONS


def test_sop_prompt_comprehensive_research_subsections(sop_prompt):
    evidence = sop_prompt.split("\n2. **核心依据与数据明细**", maxsplit=1)[1]
    evidence = evidence.split("\n3. **分歧、局限与失效条件**", maxsplit=1)[0]
    assert "综合个股研究按固定顺序展开（单项问题仅展开相关子节）" in evidence
    headings = list(re.finditer(r"^[ \t]+- `(\d+\.\d+) ([^`\n]+)`", evidence, flags=re.MULTILINE))
    assert [heading.groups() for heading in headings] == REPORT_SUBSECTIONS

    financials = evidence[headings[0].end():headings[1].start()]
    required = (
        "必报营收（注明与营业总收入口径差）",
        "归母与扣非净利润累计值及相邻相减推算的最新单季值",
        "毛利率/净利率或 ROE",
        "经营现金流与净现比",
        "资产负债率",
        "全文金额统一换算为「亿元」",
        "首次出现注明原始单位并核对量级",
    )
    missing = [rule for rule in required if rule not in financials]
    assert not missing, f"财务与盈利质量子节缺少关键约束：{missing}"

    market = evidence[headings[1].end():headings[2].start()]
    assert "MACD/RSI/布林带与量能特征" in market
    assert "结合大盘双基准指数对比区间相对强弱" in market

    valuation = evidence[headings[3].end():]
    assert "优先引用估值工具快照与 1/3/5 年历史分位" in valuation
    assert "缺可比或分位数据时明示缺失并留空" in valuation
    assert "禁止在开篇或正文主观定性高估或低估" in valuation


def test_sop_prompt_has_two_research_examples(sop_prompt):
    examples = re.findall(r"^- 宜写「([^」]+)」 / 忌写「([^」]+)」。$", sop_prompt, flags=re.MULTILINE)
    assert len(examples) == 2
    (financial_preferred, financial_avoid), (valuation_preferred, valuation_avoid) = examples
    assert "累计值" in financial_preferred and "第三季度利润" in financial_avoid
    assert "估值" in valuation_preferred and "可比公司" in valuation_preferred
    assert "安全边际" in valuation_avoid and "合理价位" in valuation_avoid


def test_sop_prompt_ends_with_compliance_rules(sop_prompt):
    research_only, trading_ban = sop_prompt.splitlines()[-2:]
    assert "只输出客观研究观察、证据与风险提示" in research_only
    assert "严禁任何交易指令、目标价、价格区间、仓位或执行计划" in trading_ban


def _find_benchmark_terms(prompt):
    forbidden_terms = ("切口", "Benchmark", "评测", "题设", "探路题", "加压", "扰动", "pass^3", "L1", "L2", "L3")
    normalized_prompt = prompt.casefold()
    return [term for term in forbidden_terms if term.casefold() in normalized_prompt]


def test_sop_prompt_has_no_benchmark_terminology(sop_prompt):
    found = _find_benchmark_terms(sop_prompt)
    assert not found, f"投研 SOP 包含评测术语：{found}"


def test_sop_prompt_allows_current_prices_in_main_text(sop_prompt):
    ban = r"(?:严禁|禁止|不得|不应|不宜|不可|不能|不允许|不要|避免|不)"
    body = r"(?:正文|主文)(?:中|内|里)?"
    mention = r"(?:直接)?(?:提及|提到|提|引用|列出|列示|写入|写进|写出|写|出现|展示|包含|报告)"
    price = r"(?:(?:当前|现时|实时|最新)(?:的)?(?:股价|股票价格|收盘价)|现价)"
    ban_in_body = rf"(?:{ban}(?:在|于)?{body}|{body}(?:应|须)?{ban}){mention}"
    patterns = (
        rf"{ban_in_body}{price}",
        rf"{price}(?:{ban_in_body}|{ban}{mention}(?:在|于)?{body})",
        rf"{ban}(?:把|将){price}{mention}(?:在|于)?{body}",
    )
    prompt_text = re.sub(r"[\s`]", "", sop_prompt)
    for pattern in patterns:
        match = re.search(pattern, prompt_text)
        assert not match, f"投研 SOP 限制正文引用行情：{match.group()}"


def test_sop_prompt_has_no_legacy_references(sop_prompt):
    forbidden_reference = (
        r"\b(?:TradingAgents(?:-CN|_CN)?|market_analyst\.py|fundamentals_analyst\.py|news_analyst\.py|"
        r"compliance_prompting(?:\.py)?|get_stock_(?:market_data|fundamentals|news)_unified|"
        r"get_a_share_prices_historical|mx_(?:finance_search_(?:notice|news)|ashare_finance_data))\b"
        r"|(?<![\w.])\.env\b"
        r"|```\s*python\b"
    )
    assert not re.search(forbidden_reference, sop_prompt, flags=re.IGNORECASE | re.MULTILINE)


def test_sop_prompt_has_no_hardcoded_credentials(sop_prompt):
    credential_patterns = (
        r"\b(?:sk-|ghp_|github_pat_|xox[baprs]-)[A-Za-z0-9_-]{16,}",
        r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
        r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----",
        r"\bBearer[ \t]+[A-Za-z0-9._~+/=-]{12,}",
        r"\b(?:[\w-]*api[_-]?key|[\w-]*access[_-]?token|secret|password|token)"
        r"[\"'`]?\s*[:=]\s*[\"'`]?[A-Za-z0-9._~+/=-]{8,}",
        r"\bhttps?://[^\s/:@]+:[^\s/@]+@",
    )
    for pattern in credential_patterns:
        if re.search(pattern, sop_prompt, flags=re.IGNORECASE):
            pytest.fail("投研 SOP 包含疑似硬编码凭据", pytrace=False)


def test_multiturn_addon_length(multiturn_addon):
    assert 200 <= len(multiturn_addon) <= 1200


def test_multiturn_addon_has_no_benchmark_terminology(multiturn_addon):
    found = _find_benchmark_terms(multiturn_addon)
    assert not found, f"多轮投研补充规范包含评测术语：{found}"


@pytest.mark.parametrize(
    "required",
    [
        pytest.param(("首轮综合研究", "后续聚焦追问"), id="turn_pacing"),
        pytest.param(("复用已有数据", "as_of", "横向对比"), id="evidence_and_cutoff"),
        pytest.param(("不编造", "累计值", "单季值", "严禁给出买卖建议"), id="research_compliance"),
    ],
)
def test_multiturn_addon_covers_required_rules(multiturn_addon, required):
    missing = [rule for rule in required if rule not in multiturn_addon]
    assert not missing, f"多轮投研补充规范缺少关键约束：{missing}"


@pytest.mark.parametrize("required", [
    pytest.param(
        ("区分事实、推断与不确定性", "禁止编造", "禁止给出买入、卖出、持有、加减仓建议，以及目标价"),
        id="research_compliance",
    ),
    pytest.param(
        ("实际最新交易日", "以实际交易日为准", "同一复权口径", "涨跌停板限制", "T+1", "ST 股票"),
        id="market_methodology",
    ),
    pytest.param(
        ("累计值", "禁止直接当作单季值", "相邻累计值相减", "注明输入与公式",
         "归母净利润与扣非归母净利润", "绝对估值、同行相对估值、历史分位与市场隐含预期"),
        id="financial_methodology",
    ),
    pytest.param(
        ("同源转载或跟进合并", "正式公告与定期报告优先于媒体报道和传闻", "结合反证，不断言单一因果"),
        id="disclosure_evidence",
    ),
    pytest.param(
        ("双层工具路由", "内圈核心精算工具", "使用 `tool_search` 按需搜索并调用",
         "外部实时 MCP 不支持历史截断", "显式传入 `as_of`",
         "支持仅传 `as_of` 与 `query`，按需附带 `symbol`", "`calculate` 无需传入 `symbol` 或 `as_of`",
         "优先复用本会话已有数据", "如实说明缺失及其影响"),
        id="tool_routing_and_cutoff",
    ),
])
def test_chat_system_prompt_preserves_methodology(chat_system_prompt, required):
    missing = [rule for rule in required if rule not in chat_system_prompt]
    assert not missing, f"投研对话规范缺少关键约束：{missing}"


def test_chat_system_prompt_delegates_report_structure_to_skill(chat_system_prompt):
    assert "请按需加载项目内置的 `comprehensive-stock-report` 技能" in chat_system_prompt
    assert "无需强行套用长研报的固定四段大纲" in chat_system_prompt
    report_headings = "|".join(re.escape(heading) for _, heading in REPORT_SECTIONS + REPORT_SUBSECTIONS)
    hardcoded_headings = re.findall(
        rf"^[ \t#*-]*(?:\d+(?:\.\d+)?\.?[ \t]+)?[*`]*({report_headings})",
        chat_system_prompt,
        flags=re.MULTILINE,
    )
    assert not hardcoded_headings, f"投研对话规范包含固定研报标题：{hardcoded_headings}"


def test_chat_system_prompt_has_no_benchmark_terminology(chat_system_prompt):
    found = _find_benchmark_terms(chat_system_prompt)
    assert not found, f"投研对话规范包含评测术语：{found}"


def test_report_skill_frontmatter(report_skill):
    prefix, frontmatter, body = re.split(r"^---[ \t]*$", report_skill, maxsplit=2, flags=re.MULTILINE)
    assert prefix == "" and body.strip()
    metadata = yaml.safe_load(frontmatter)
    assert isinstance(metadata, dict)
    assert metadata["name"] == "comprehensive-stock-report"
    assert isinstance(metadata["description"], str) and metadata["description"].strip()


def test_report_skill_covers_six_tool_baseline(report_skill):
    baseline = report_skill.split("## 一、默认取数基线", maxsplit=1)[1].split("## 二、", maxsplit=1)[0]
    tools = dict(re.findall(r"`mcp__stock_eval_proxy__(\w+)`[^\n]*?：([^\n]+)", baseline))
    assert tools.keys() == {
        "get_prices", "get_market_context", "get_financials", "get_valuation", "get_announcements", "get_news",
    }
    assert "近 3 个月且固定前复权（`qfq`）" in tools["get_prices"]
    assert "同窗的近 3 个月双基准指数" in tools["get_market_context"]
    assert "近 4–5 个可比报告期" in tools["get_financials"]
    assert "1/3/5 年历史分位" in tools["get_valuation"]
    assert "近 6 个月正式披露" in tools["get_announcements"]
    assert "近 1 个月报道线索" in tools["get_news"]


def test_report_skill_preserves_structure_and_consistency_check(report_skill):
    structure, review = report_skill.split("## 二、统一四段输出骨架", maxsplit=1)[1].split("## 三、交稿前自洽复核")
    assert re.findall(r"^(\d+)\. \*\*(.+?)\*\*", structure, flags=re.MULTILINE) == REPORT_SECTIONS
    assert re.findall(r"^[ \t]+- `(\d+\.\d+) ([^`\n]+)`", structure, flags=re.MULTILINE) == REPORT_SUBSECTIONS
    assert "核心结论中的数值、单位、统计口径与估值定性" in review
    assert "必须与第 2 段正文及第 3 段局限说明完全一致" in review


def test_report_skill_has_no_benchmark_terminology(report_skill):
    found = _find_benchmark_terms(report_skill)
    assert not found, f"综合个股研报技能包含评测术语：{found}"


def test_pi_settings_session_and_compaction(pi_settings):
    assert pi_settings["sessionDir"] == "logs/pi_sessions"
    compaction = pi_settings["compaction"]
    assert compaction["enabled"] is True
    assert compaction["reserveTokens"] == 200000
    assert compaction["keepRecentTokens"] == 32000


@pytest.mark.parametrize("model", ["deepseek/deepseek-flash", "deepseek/deepseek-v4-pro"])
def test_pi_settings_compaction_model_overrides(pi_settings, model):
    override = pi_settings["compaction"]["modelOverrides"][model]
    assert override["reserveTokens"] == 200000
    assert override["keepRecentTokens"] == 32000
