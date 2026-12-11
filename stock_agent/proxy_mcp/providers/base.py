"""Normalized data interfaces for upstream adapters."""

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field, JsonValue

from ..schemas import Record, Status, ToolRequest


class ProviderResponse(BaseModel):
    """Keep the upstream JSON payload separate from records normalized by the adapter."""

    raw_response: JsonValue
    records: list[Record] = Field(default_factory=list)
    status: Status = "ok"
    warnings: list[str] = Field(default_factory=list)
    source: str | None = None


class DataProvider(ABC):
    source: str
    data_version: str

    @abstractmethod
    async def get_prices(self, request: ToolRequest) -> ProviderResponse:
        """Normalize trade_date to YYYY-MM-DD in the exchange's local calendar."""

    @abstractmethod
    async def get_valuation(self, request: ToolRequest) -> ProviderResponse:
        """Provide historical daily valuations with a YYYY-MM-DD trade_date."""

    @abstractmethod
    async def get_market_context(self, request: ToolRequest) -> ProviderResponse:
        """Provide daily benchmark prices and optional dated industry-sector performance."""

    @abstractmethod
    async def get_financials(self, request: ToolRequest) -> ProviderResponse:
        """Provide verified NOTICE_DATE, UPDATE_DATE when available, and single_quarter/cumulative period_type."""

    @abstractmethod
    async def get_news(self, request: ToolRequest) -> ProviderResponse:
        """Normalize publication time to published_at, preserving its original date or time precision."""

    @abstractmethod
    async def get_announcements(self, request: ToolRequest) -> ProviderResponse:
        """Normalize publication time to published_at, preserving its original date or time precision."""

    async def get_corporate_actions(self, request: ToolRequest) -> ProviderResponse:
        return self._unsupported("get_corporate_actions")

    async def get_shareholders(self, request: ToolRequest) -> ProviderResponse:
        return self._unsupported("get_shareholders")

    async def get_trading_sentiment(self, request: ToolRequest) -> ProviderResponse:
        return self._unsupported("get_trading_sentiment")

    async def get_macro_industry(self, request: ToolRequest) -> ProviderResponse:
        return self._unsupported("get_macro_industry")

    def _unsupported(self, tool_name: str) -> ProviderResponse:
        return ProviderResponse(
            status="unavailable", raw_response=None, warnings=[f"{self.source} does not support {tool_name}."],
        )


class StubProvider(DataProvider):
    source = "stub"
    data_version = "stub-v1"

    async def get_prices(self, request: ToolRequest) -> ProviderResponse:
        return self._unavailable()

    async def get_valuation(self, request: ToolRequest) -> ProviderResponse:
        return self._unavailable()

    async def get_market_context(self, request: ToolRequest) -> ProviderResponse:
        return self._unavailable()

    async def get_financials(self, request: ToolRequest) -> ProviderResponse:
        return self._unavailable()

    async def get_news(self, request: ToolRequest) -> ProviderResponse:
        return self._unavailable()

    async def get_announcements(self, request: ToolRequest) -> ProviderResponse:
        return self._unavailable()

    @staticmethod
    def _unavailable() -> ProviderResponse:
        return ProviderResponse(
            status="unavailable",
            raw_response=None,
            warnings=["No upstream data provider is configured."],
        )
