import json

import pytest

from proxy_mcp.model_formatter import format_tool_response_for_model
from proxy_mcp.schemas import ResponseMeta, ToolResponse


def _response(records, *, status="ok", warnings=(), summary=None):
    return ToolResponse(
        status=status,
        source="eastmoney",
        as_of="2026-11-30",
        warnings=list(warnings),
        summary=summary,
        records=records,
        raw_ref="file:///proxy_trace.jsonl#tool_call_id=test-call",
        meta=ResponseMeta(
            run_id="test-run", tool_call_id="test-call", cache_hit=False,
            mock_mode=False, scenario="default", data_version="test-v1",
        ),
    )


def _financial_sections(text):
    sections = {}
    for block in text.split("\n### ")[1:]:
        statement, *rows = block.strip().splitlines()
        header, separator, *data = [row[1:-1].split("|") for row in rows if row.startswith("|")]
        assert separator == ["---"] * len(header)
        assert all(len(row) == len(header) for row in data)
        fields = {field: values for field, *values in data}
        assert len(fields) == len(data)
        sections[statement] = (header, fields)
    return sections


def _value_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def test_prices_orders_known_columns_and_retains_all_extras():
    response = _response(
        [
            {"close": 10.125, "provider": "东财", "amount": 123456789012345678, "volume": 0,
             "trade_date": "2026-11-26", "adjust": "none", "low": 10, "high": 11, "open": "10.0100"},
            {"trade_date": "2026-11-27", "close": 11, "revised": False, "provider": "同花顺"},
        ],
        warnings=("价格含原始单位。", "个别数据源缺失。"),
        summary={"窗口": "最近两日", "total_records": 2},
    )
    before = response.model_copy(deep=True)

    text = format_tool_response_for_model("get_prices", response)

    assert text.splitlines() == [
        "status: ok", "source: eastmoney", "as_of: 2026-11-30", "warnings:",
        "- 价格含原始单位。", "- 个别数据源缺失。", 'summary: {"窗口":"最近两日","total_records":2}',
        "records:", "",
        "|trade_date|open|high|low|close|volume|amount|adjust|provider|revised|",
        "|---|---|---|---|---|---|---|---|---|---|",
        "|2026-11-26|10.0100|11|10|10.125|0|123456789012345678|none|东财|-|",
        "|2026-11-27|-|-|-|11|-|-|-|同花顺|false|",
    ]
    assert response == before


def test_valuation_formats_priority_columns_as_compact_markdown():
    response = _response([
        {"pb": 2, "total_shares": 200, "close": 40, "circulating_shares": 100, "pcf_ttm": 8,
         "trade_date": "2026-11-26", "peg": None, "ps_ttm": 4, "daily_change_pct": 0,
         "pe_static": -15, "total_market_cap": 8000, "pe_ttm": -16, "circulating_market_cap": 4000},
        {"trade_date": "2026-11-27", "pe_ttm": 20, "pb": 2.5},
    ], summary={"history_percentiles": {"pb": {"1y": {"percentile_pct": 72.5}}}})
    before = response.model_copy(deep=True)

    text = format_tool_response_for_model("get_valuation", response)

    assert 'summary: {"history_percentiles":{"pb":{"1y":{"percentile_pct":72.5}}}}\nrecords:' in text
    assert text.split("records:\n\n", 1)[1].splitlines() == [
        "|trade_date|close|total_market_cap|pe_ttm|pe_static|pb|ps_ttm|pcf_ttm|peg|total_shares|"
        "circulating_market_cap|circulating_shares|daily_change_pct|",
        "|" + "---|" * 13,
        "|2026-11-26|40|8000|-16|-15|2|4|8|-|200|4000|100|0|",
        "|2026-11-27|-|-|20|-|2.5|-|-|-|-|-|-|-|",
    ]
    assert len(text) < len(response.model_dump_json())
    assert response == before


@pytest.mark.parametrize("with_stock", [True, False])
def test_valuation_formats_industry_benchmark_below_stock_table(with_stock):
    industry = {
        "record_type": "industry_valuation", "index_code": "801120.SI", "index_name": "食品饮料(申万)",
        "trade_date": "2026-11-27", "pe": 20, "pb": 4, "pe_percentile_pct": 42.71,
        "pb_percentile_pct": None, "pe_sample_days": 1000, "source": "wind:get_index_fundamentals",
    }
    stock = {"trade_date": "2026-11-27", "pe_ttm": 30, "pb": 3}
    response = _response([industry, stock] if with_stock else [industry])

    text = format_tool_response_for_model("get_valuation", response)

    assert text.split("records:\n\n", 1)[1].splitlines() == [
        *(["|trade_date|pe_ttm|pb|", "|---|---|---|", "|2026-11-27|30|3|", ""] if with_stock else []),
        "### industry_benchmark",
        "- index_code=801120.SI | index_name=食品饮料(申万) | trade_date=2026-11-27 | pe=20 | pb=4 | "
        "pe_percentile_pct=42.71% | pe_sample_days=1000 | source=wind:get_index_fundamentals",
    ]


_STATEMENT_ITEMS = {
    "income": (
        "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "INTEREST_INCOME", "EARNED_PREMIUM", "FEE_COMMISSION_INCOME",
        "TOTAL_OPERATE_COST", "OPERATE_COST", "INTEREST_EXPENSE", "FEE_COMMISSION_EXPENSE", "RESEARCH_EXPENSE",
        "BUSINESS_TAX_SURCHARGE", "SALE_EXPENSE", "MANAGE_EXPENSE", "FINANCE_EXPENSE", "INTEREST_PAYABLE",
        "INTEREST_RECEIVABLE", "OTHER_INCOME", "INVEST_INCOME", "INVEST_JOINT_INCOME", "EXCHANGE_GAIN",
        "FAIRVALUE_CHANGE_INCOME", "CREDIT_IMPAIRMENT_INCOME", "ASSET_IMPAIRMENT_INCOME", "ASSET_DISPOSAL_INCOME",
        "OPERATE_PROFIT", "NONBUSINESS_INCOME", "NONBUSINESS_EXPENSE", "TOTAL_PROFIT", "INCOME_TAX", "NETPROFIT",
        "CONTINUED_NETPROFIT", "PARENT_NETPROFIT", "MINORITY_INTEREST", "DEDUCT_PARENT_NETPROFIT", "BASIC_EPS",
        "DILUTED_EPS", "OTHER_COMPRE_INCOME", "PARENT_OCI", "MINORITY_OCI", "TOTAL_COMPRE_INCOME",
    ),
    "balance": (
        "MONETARYFUNDS", "TRADE_FINASSET", "DERIVE_FINASSET", "NOTE_RECE", "ACCOUNTS_RECE", "NOTE_ACCOUNTS_RECE",
        "RECEIVABLES_FINANCING", "PREPAYMENT", "OTHER_RECE", "INVENTORY", "CONTRACT_ASSET", "CURRENT_ASSET_OTHER",
        "TOTAL_CURRENT_ASSETS", "DEBT_INVEST", "OTHER_DEBT_INVEST", "LONG_EQUITY_INVEST", "INVEST_REALESTATE",
        "FIXED_ASSET", "CONSTRUCTION_IN_PROGRESS", "USERIGHT_ASSET", "INTANGIBLE_ASSET", "DEVELOP_EXPENSE", "GOODWILL",
        "LONG_PREPAID_EXPENSE", "DEFER_TAX_ASSET", "TOTAL_NONCURRENT_ASSETS", "TOTAL_ASSETS", "SHORT_LOAN",
        "ACCOUNTS_PAYABLE", "CONTRACT_LIAB", "STAFF_SALARY_PAYABLE", "TAX_PAYABLE", "TOTAL_CURRENT_LIAB", "LONG_LOAN",
        "LEASE_LIAB", "DEFER_TAX_LIAB", "TOTAL_NONCURRENT_LIAB", "TOTAL_LIABILITIES", "TOTAL_PARENT_EQUITY", "TOTAL_EQUITY",
    ),
    "cashflow": (
        "SALES_SERVICES", "RECEIVE_TAX_REFUND", "RECEIVE_OTHER_OPERATE", "TOTAL_OPERATE_INFLOW", "BUY_SERVICES",
        "PAY_STAFF_CASH", "PAY_ALL_TAX", "PAY_OTHER_OPERATE", "TOTAL_OPERATE_OUTFLOW", "NETCASH_OPERATE",
        "WITHDRAW_INVEST", "RECEIVE_INVEST_INCOME", "DISPOSAL_LONG_ASSET", "DISPOSAL_SUBSIDIARY_OTHER",
        "RECEIVE_OTHER_INVEST", "TOTAL_INVEST_INFLOW", "CONSTRUCT_LONG_ASSET", "INVEST_PAY_CASH",
        "OBTAIN_SUBSIDIARY_OTHER", "PAY_OTHER_INVEST", "TOTAL_INVEST_OUTFLOW", "NETCASH_INVEST", "ACCEPT_INVEST_CASH",
        "SUBSIDIARY_ACCEPT_INVEST", "RECEIVE_LOAN_CASH", "RECEIVE_OTHER_FINANCE", "TOTAL_FINANCE_INFLOW",
        "PAY_DEBT_CASH", "ASSIGN_DIVIDEND_PORFIT", "SUBSIDIARY_PAY_DIVIDEND", "PAY_OTHER_FINANCE",
        "TOTAL_FINANCE_OUTFLOW", "NETCASH_FINANCE", "RATE_CHANGE_EFFECT", "CCE_ADD", "BEGIN_CCE", "END_CCE",
        "DEPR_FA_IR_BIOLOGY", "AMORTIZE_INTANGIBLE_ASSET", "AMORTIZE_LONG_PREPAID_EXPENSE",
    ),
}


def test_financials_compact_three_four_period_statements_without_losing_values():
    periods = [
        ("2026-09-30", "三季报", "2026-10-29"),
        ("2025-12-31", "年报", "2026-04-27"),
        ("2026-06-30", "半年报", "2026-08-28"),
        ("2026-03-31", "一季报", "2026-04-27"),
    ]
    records = []
    for period_index, (date, report_name, disclosed) in enumerate(periods):
        for statement in ("cashflow", "income", "balance"):
            fields = _STATEMENT_ITEMS[statement]
            amounts = {field: (index + 1) * 105_031_001 + period_index for index, field in enumerate(fields)}
            amounts.update({fields[1]: 0, fields[2]: -1234.5678901234567 - period_index})
            records.append({
                **amounts, "statement": statement, "symbol": "600519.SH", "SECURITY_NAME_ABBR": "贵州茅台",
                "REPORT_DATE": date, "report_date": date, "REPORT_TYPE": report_name,
                "REPORT_DATE_NAME": f"{date[:4]}年{report_name}", "NOTICE_DATE": disclosed, "UPDATE_DATE": disclosed,
                "CURRENCY": "CNY", "UNIT": "元", "period_type": "cumulative",
                "update_status": "on_or_before_as_of", "values_withheld": False,
                "quality_flags": {"skipped": False, "is_loss_making": False, "anomalies": []},
                "DISCLOSURE_ROUNDING_ORIGINAL": "0.123456789012345678901000",
            })
    response = _response(records, summary={"returned_records": 12, "超过截止日": False})
    before = response.model_copy(deep=True)

    text = format_tool_response_for_model("get_financials", response)

    json_size = len(response.model_dump_json().encode("utf-8"))
    model_size = len(text.encode("utf-8"))
    assert model_size <= 0.60 * json_size, (model_size, json_size)
    sections = _financial_sections(text)
    assert list(sections) == ["income", "balance", "cashflow"]
    for statement, (headers, table_rows) in sections.items():
        assert headers == ["field", *(date for date, _, _ in periods)]
        assert list(table_rows)[:11] == [
            "REPORT_DATE", "report_date", "REPORT_TYPE", "REPORT_DATE_NAME", "NOTICE_DATE", "UPDATE_DATE",
            "CURRENCY", "period_type", "update_status", "values_withheld", "quality_flags",
        ]
        statement_records = [record for record in records if record["statement"] == statement]
        assert set(table_rows) == set().union(*(record.keys() for record in statement_records))
        for index, record in enumerate(statement_records):
            assert {field: values[index] for field, values in table_rows.items()} == {
                field: _value_text(value) for field, value in record.items()
            }
    assert response == before


def test_financial_conflicts_keep_both_versions_in_input_order():
    date = "2026-09-30"
    first = {"report_date": date, "statement": "income", "revenue": 9007199254740993,
             "source": "东财", "original_only": 0}
    other = {"REPORT_DATE": date, "statement": "provider-specific", "OTHER_ITEM": 123}
    second = {"REPORT_DATE": date, "statement": "income", "revenue": 9007199254740995,
              "source": "同花顺", "revision_only": -42}
    response = _response([first, other, second], status="conflict", warnings=("同一报告期存在两个版本。",))

    text = format_tool_response_for_model("get_financials", response)

    assert text.splitlines()[0] == "status: conflict"
    assert "- 同一报告期存在两个版本。" in text
    sections = _financial_sections(text)
    assert list(sections) == ["income", "other"]
    headers, rows = sections["income"]
    assert headers == ["field", f"{date} (#1)", f"{date} (#2)"]
    assert set(rows) == first.keys() | second.keys()
    for index, record in enumerate((first, second)):
        assert {field: values[index] for field, values in rows.items()} == {
            field: _value_text(record[field]) if field in record else "-" for field in rows
        }
    assert sections["other"] == (["field", date], {field: [_value_text(value)] for field, value in other.items()})


def test_financial_withheld_cells_never_borrow_values_from_other_periods():
    response = _response([
        {"REPORT_DATE": "2026-09-30", "statement": "balance", "UPDATE_DATE": None,
         "update_status": "missing", "values_withheld": False, "TOTAL_ASSETS": 654321,
         "EMPTY_AMOUNT": None, "BLANK_AMOUNT": "", "ZERO_AMOUNT": 0},
        {"REPORT_DATE": "2026-06-30", "statement": "balance", "UPDATE_DATE": "2026-12-01",
         "update_status": "after_as_of", "values_withheld": True,
         "quality_flags": {"skipped": True, "reason": "values_withheld", "estimate_signals": [],
                           "anomalies": [{"field": "TOTAL_ASSETS", "value": 123456789}]},
         "LATE_ONLY_AMOUNT": 987654321},
    ])
    before = response.model_copy(deep=True)

    text = format_tool_response_for_model("get_financials", response)

    _, rows = _financial_sections(text)["balance"]
    assert rows["values_withheld"] == ["false", "true"]
    assert rows["TOTAL_ASSETS"] == ["654321", "-"]
    assert rows["ZERO_AMOUNT"] == ["0", "-"]
    assert rows["UPDATE_DATE"] == ["-", "2026-12-01"]
    assert rows["update_status"] == ["missing", "after_as_of"]
    assert rows["quality_flags"] == ["-", '{"skipped":true,"reason":"values_withheld","estimate_signals":[]}']
    assert not {"EMPTY_AMOUNT", "BLANK_AMOUNT", "LATE_ONLY_AMOUNT"} & rows.keys()
    assert all(secret not in text for secret in ("987654321", "123456789"))
    assert response == before


@pytest.mark.parametrize(
    ("tool_name", "record", "escaped_lines"),
    [
        ("get_prices", {"trade_date": "2026-11-27", "冲突|来源\n标记": "甲|乙\r\n丙\r丁\n戊"},
         [r"|trade_date|冲突\|来源<br>标记|", r"|2026-11-27|甲\|乙<br>丙<br>丁<br>戊|"]),
        ("get_financials", {"statement": "income", "report_date": "一期|更正\n附注", "字段|名称": "甲|乙\n丙"},
         [r"|field|一期\|更正<br>附注|", r"|字段\|名称|甲\|乙<br>丙|"]),
    ],
)
def test_table_escapes_pipes_and_line_breaks_in_headers_and_values(tool_name, record, escaped_lines):
    text = format_tool_response_for_model(tool_name, _response([record]))

    assert all(line in text.splitlines() for line in escaped_lines)


@pytest.mark.parametrize(("tool_name", "title", "body_field"), [
    ("get_announcements", "年度业绩公告", "summary"),
    ("get_news", "经营情况更新", "content"),
])
def test_publications_keep_body_text_unescaped_and_place_url_below_it(tool_name, title, body_field):
    body = '董事会披露 "经营数据"。\n第二行保留原文 | 与路径 C:\\资料'
    url = "https://example.test/publication?stock=600519&item=1"
    response = _response([
        {"published_at": "2026-11-27T09:00:00+08:00", "title": title,
         "source": "证券交易所", "event_id": 0, body_field: body, "url": url},
        {"published_at": "2026-11-26", "title": "后续事项", "snippet": "第二条正文。", "url": None},
    ])
    before = response.model_copy(deep=True)

    text = format_tool_response_for_model(tool_name, response)

    assert text.split("records:\n\n", 1)[1] == (
        f"[1] 2026-11-27T09:00:00+08:00 | {title} | source=证券交易所 | event_id=0\n"
        f"{body}\n{url}\n\n[2] 2026-11-26 | 后续事项\n第二条正文。"
    )
    assert response == before


@pytest.mark.parametrize("tool_name", [
    "get_financials", "get_prices", "get_announcements", "get_news", "get_valuation", "get_market_context",
])
@pytest.mark.parametrize("status", ["empty", "timeout", "error"])
def test_no_records_keeps_status_and_warnings(tool_name, status):
    response = _response([], status=status, warnings=("上游警告一。", "上游警告二。"), summary={})

    text = format_tool_response_for_model(tool_name, response)

    assert text.splitlines() == [
        f"status: {status}", "source: eastmoney", "as_of: 2026-11-30", "warnings:",
        "- 上游警告一。", "- 上游警告二。", "records: []",
    ]
