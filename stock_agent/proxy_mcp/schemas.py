"""Shared input, output and normalized timestamp contracts."""

import re
from datetime import date, datetime, time
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

ToolName = Literal[
    "get_prices", "get_financials", "get_news", "get_announcements", "get_valuation", "get_market_context",
]
TOOL_DESCRIPTIONS: dict[ToolName, str] = {
    "get_prices": "Get historical prices within a point-in-time cutoff.",
    "get_financials": "Get standardized income statements, balance sheets, and cash flow statements by "
    "reporting period (REPORT_DATE, inclusive start_date/end_date). Use as_of as the disclosure and revision "
    "cutoff (NOTICE_DATE and UPDATE_DATE). Free-text keyword search is unsupported. Use get_announcements "
    "for regulatory or operating metrics outside the statements, such as NPL ratio, NIM, or operating data.",
    "get_news": "Get news verified to have been published through the cutoff.",
    "get_announcements": "Get company announcements verified to have been published through the cutoff.",
    "get_valuation": "Get historical daily valuations through as_of, including total and circulating market cap, "
    "total and circulating shares, PE-TTM, static PE, PB, PS, PCF, and PEG. Includes 1-year, 3-year, and 5-year "
    "historical PE-TTM and PB percentiles. Omit start_date or allow enough history for multi-year percentiles. "
    "Use limit to control the number of recent detail rows.",
    "get_market_context": "Get daily index prices and window returns through as_of for two benchmarks "
    "matched to the target stock: the CSI 300 and its listing-board index. Use the benchmark returns "
    "to calculate the stock's excess return (alpha). Includes optional industry-sector performance.",
}
MockScenario = Literal["timeout", "empty", "conflict"]
Scenario = Literal["default", "timeout", "empty", "conflict"]
Status = Literal["ok", "empty", "conflict", "timeout", "unavailable", "error"]
Record = dict[str, JsonValue]
PriceAdjustment = Annotated[
    Literal["qfq", "hfq", "none"] | None,
    Field(description="Price adjustment. Omit for unadjusted prices."),
]
FinancialStatement = Annotated[
    Literal["all", "income", "balance", "cashflow"] | None,
    Field(description="Financial statement to retrieve. Omit for all three."),
]
RecordLimit = Annotated[int | None, Field(ge=0, description="Maximum number of records after cutoff filtering.")]

MARKET_TZ = ZoneInfo("Asia/Shanghai")
ISO_DATE = r"\d{4}-\d{2}-\d{2}"
ISO_DATE_OR_TIME = re.compile(
    rf"{ISO_DATE}(?:[T ]\d{{2}}:\d{{2}}(?::\d{{2}}(?:\.\d{{1,6}})?)?"
    r"(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)?)?"
)


def parse_market_time(value: object) -> date | datetime:
    if not isinstance(value, str) or not ISO_DATE_OR_TIME.fullmatch(value):
        raise ValueError("expected an ISO date or timestamp")
    if len(value) == 10:
        return date.fromisoformat(value)
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        return instant.replace(tzinfo=MARKET_TZ)
    try:
        return instant.astimezone(MARKET_TZ)
    except OverflowError as error:
        raise ValueError("timestamp is out of range in Asia/Shanghai") from error


def end_of_day(day: date) -> datetime:
    return datetime.combine(day, time.max, tzinfo=MARKET_TZ)


class _RequestFields(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(description="Stock symbol, for example 600519.SH.")
    as_of: str = Field(
        description="Inclusive cutoff as YYYY-MM-DD (end of day in Asia/Shanghai) or an ISO timestamp. "
        "Timestamps without an offset use Asia/Shanghai."
    )
    start_date: date | None = Field(default=None, description="Inclusive range start as YYYY-MM-DD.")
    end_date: date | None = Field(default=None, description="Inclusive range end as YYYY-MM-DD.")

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        symbol = value.strip().upper()
        if not re.fullmatch(r"[A-Z0-9]+(?:[.-][A-Z0-9]+)*", symbol):
            raise ValueError("invalid stock symbol")
        return symbol

    @field_validator("as_of")
    @classmethod
    def normalize_as_of(cls, value: str) -> str:
        return parse_market_time(value.strip()).isoformat()

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def validate_range_date(cls, value: object) -> date | None:
        if value is None or type(value) is date:
            return value
        if not isinstance(value, str) or not re.fullmatch(ISO_DATE, value):
            raise ValueError("expected YYYY-MM-DD")
        return date.fromisoformat(value)

    @model_validator(mode="after")
    def validate_range_order(self) -> Self:
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date")
        return self


class ToolRequest(_RequestFields):
    adjust: PriceAdjustment = None
    statement: FinancialStatement = None
    query: str | None = Field(default=None, description="Additional search or financial query text.")
    limit: RecordLimit = None

    @property
    def cutoff(self) -> datetime:
        value = parse_market_time(self.as_of)
        return value if isinstance(value, datetime) else end_of_day(value)


class BaseToolRequest(_RequestFields):
    limit: RecordLimit = None

    def to_tool_request(self) -> ToolRequest:
        """Carry already validated fields into the internal request."""
        return ToolRequest.model_construct(**self.model_dump(exclude_unset=True))


class PricesRequest(BaseToolRequest):
    adjust: PriceAdjustment = None


class FinancialsRequest(BaseToolRequest):
    statement: FinancialStatement = None


class NewsRequest(BaseToolRequest):
    query: str | None = Field(default=None, description="Keywords to search in news.")


class AnnouncementsRequest(BaseToolRequest):
    query: str | None = Field(default=None, description="Keywords to search in company announcements.")


class ValuationRequest(BaseToolRequest):
    """Query daily valuation history through a point-in-time cutoff."""


class MarketContextRequest(BaseToolRequest):
    """Query benchmarks and optional sector performance through a point-in-time cutoff."""

    limit: int | None = Field(default=None, ge=0, description="Number of recent rows per benchmark (default 5, max 60).")


TOOL_REQUEST_MODELS: dict[ToolName, type[BaseToolRequest]] = {
    "get_prices": PricesRequest,
    "get_financials": FinancialsRequest,
    "get_news": NewsRequest,
    "get_announcements": AnnouncementsRequest,
    "get_valuation": ValuationRequest,
    "get_market_context": MarketContextRequest,
}


class ResponseMeta(BaseModel):
    run_id: str
    tool_call_id: str
    cache_hit: bool
    mock_mode: bool
    scenario: Scenario
    data_version: str


class ToolResponse(BaseModel):
    status: Status
    source: str
    as_of: str
    summary: Record | None
    warnings: list[str]
    records: list[Record]
    raw_ref: str
    meta: ResponseMeta
