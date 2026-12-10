"""Wind MCP industry index valuation snapshots."""

import json
import re
from datetime import date
from unicodedata import normalize

from ..schemas import Record, ToolRequest, parse_market_time
from .base import ProviderResponse
from .mcp_http import McpError, McpHttpClient, McpProvider
from .normalization import ashare_symbol, number

WIND_URL = "https://mcp.wind.com.cn/vserver_wind_tools/mcp/"
_TOOL_NAME = "get_index_fundamentals"
_VALUATION_SOURCE = f"wind:{_TOOL_NAME}"
_METRIC_FIELDS = ("pe", "pb", "pe_percentile_pct", "pb_percentile_pct", "pe_rank", "pe_sample_days",
                  "pb_rank", "pb_sample_days")
_METADATA_COLUMNS = {
    "wind代码": "index_code", "日期": "trade_date", "交易日期": "trade_date", "交易日": "trade_date",
    "指数名称": "index_name", "证券名称": "index_name", "wind名称": "index_name", "名称": "index_name",
    "指数简称": "index_name", "证券简称": "index_name", "wind简称": "index_name", "简称": "index_name",
}


def _metric(label: str) -> str | None:
    if "市盈率" in label:
        return "pe"
    if "市净率" in label:
        return "pb"
    match = re.search(r"(?<![a-z])(pe|pb)(?:ttm|lf)?(?![a-z0-9])", label)
    return match[1] if match else None


def _column_fields(columns: list[str]) -> dict[str, str]:
    labels = ["".join(normalize("NFKC", column).casefold().split()) for column in columns]
    metrics = {_metric(label) for label in labels} - {None}
    table_metric = next(iter(metrics)) if len(metrics) == 1 else None
    fields = {}
    for column, label in zip(columns, labels, strict=True):
        if label in _METADATA_COLUMNS:
            fields[column] = _METADATA_COLUMNS[label]
            continue
        metric = _metric(label)
        if any(marker in label for marker in ("最大排名", "样本", "总排名", "maxrank", "max_rank", "sample")):
            suffix = "_sample_days"
        elif any(marker in label for marker in ("排名", "rank")):
            suffix = "_rank"
        elif any(marker in label for marker in ("分位", "percentile")):
            suffix = "_percentile_pct"
        else:
            suffix = ""
        metric = metric or (table_metric if suffix else None)
        if metric:
            fields[column] = f"{metric}{suffix}"
    return fields


def _metric_value(field: str, value: object) -> float | int | None:
    explicit_pct = isinstance(value, str) and value.strip().endswith(("%", "％"))
    if explicit_pct and isinstance(value, str) and field.endswith("_percentile_pct"):
        value = value.strip()[:-1]
    numeric = number(value)
    if numeric is None:
        return None
    if field.endswith("_percentile_pct"):
        if numeric < 0:
            return None
        return round(numeric * 100 if not explicit_pct and numeric <= 1 else numeric, 2)
    if field.endswith(("_rank", "_sample_days")):
        return int(numeric) if numeric.is_integer() else None
    return numeric


def _industry_valuations(payload: Record) -> list[Record]:
    data = payload.get("data")
    tables = data.get("data") if isinstance(data, dict) else None
    if not isinstance(tables, list):
        raise McpError("Wind returned an unrecognized table response.")

    records: dict[tuple[str, str], Record] = {}
    for table in tables:
        if not isinstance(table, dict):
            raise McpError("Wind returned an unrecognized table.")
        columns, rows = table.get("columns"), table.get("rows")
        if not isinstance(columns, list) or not isinstance(rows, list):
            raise McpError("Wind returned an unrecognized table.")
        column_names = []
        for column in columns:
            if isinstance(column, str):
                column_names.append(column)
            elif isinstance(column, dict) and isinstance(name := column.get("name"), str) and name.strip():
                column_names.append(name)
            else:
                raise McpError("Wind returned an unrecognized table.")
        fields = _column_fields(column_names)
        for row in rows:
            if isinstance(row, list) and len(row) == len(column_names):
                row = dict(zip(column_names, row, strict=True))
            if not isinstance(row, dict):
                raise McpError("Wind returned an unrecognized table row.")
            values = {field: row.get(column) for column, field in fields.items() if row.get(column) is not None}
            code = values.get("index_code")
            if not isinstance(code, str) or not code.strip():
                continue
            try:
                day = parse_market_time(values.get("trade_date"))
            except ValueError:
                continue
            if type(day) is not date:
                continue

            code, trade_date = code.strip(), day.isoformat()
            record = records.setdefault((code, trade_date), {
                "record_type": "industry_valuation", "index_code": code, "index_name": None,
                "trade_date": trade_date, **dict.fromkeys(_METRIC_FIELDS), "source": _VALUATION_SOURCE,
            })
            name = values.get("index_name")
            if isinstance(name, str) and name.strip():
                record["index_name"] = name.strip()
            for field in _METRIC_FIELDS:
                if (value := _metric_value(field, values.get(field))) is not None:
                    record[field] = value
    return [record for record in records.values() if any(record[field] is not None for field in _METRIC_FIELDS)]


class WindProvider(McpProvider):
    source = "wind"
    data_version = "wind-mcp-v1"

    def __init__(self, client: McpHttpClient | None = None):
        super().__init__(client or McpHttpClient(
            WIND_URL, "Authorization", "WIND_API_TOKEN", auth_prefix="Bearer ", timeout=25,
        ))

    async def get_valuation(self, request: ToolRequest) -> ProviderResponse:
        code, exchange = ashare_symbol(request.symbol)
        symbol = f"{code}.{exchange}"
        cutoff = request.cutoff.date()
        target_date = min(request.end_date or cutoff, cutoff).isoformat()
        arguments = {"question": f"查询{symbol}所属申万一级行业指数截至{target_date}的PE、PB及其历史分位"}
        response = await self._call_tool(
            "market_call_tool", {"toolName": _TOOL_NAME, "arguments": json.dumps(arguments, ensure_ascii=False)},
            _industry_valuations,
        )
        return response.model_copy(update={"source": _VALUATION_SOURCE})

    def _unavailable(self) -> ProviderResponse:
        state = "configured" if self.client.configured else "unset"
        return ProviderResponse(
            source=self.source, status="unavailable", raw_response=None,
            warnings=[f"WindProvider is reserved for future integration. {self.client.auth_env} is {state}."],
        )
