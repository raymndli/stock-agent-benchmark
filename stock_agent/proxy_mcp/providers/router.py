"""Select an upstream for each tool and retain the source of the selected result."""

import asyncio

import httpx

from ..as_of_filter import filter_as_of
from ..schemas import Record, ToolName, ToolRequest
from .akshare_provider import AkShareProvider
from .base import DataProvider, ProviderResponse
from .eastmoney_provider import EastmoneyProvider
from .hithink_provider import HithinkProvider
from .normalization import ashare_symbol
from .wind_provider import WindProvider

MARKET_SECTOR_TIMEOUT_SECONDS = 5
WIND_VALUATION_TIMEOUT_SECONDS = 20


class RoutedProvider(DataProvider):
    source = "routed"

    def __init__(
        self, *, hithink: HithinkProvider | None = None,
        akshare: AkShareProvider | None = None, eastmoney: EastmoneyProvider | None = None,
        wind: WindProvider | None = None,
    ):
        self.hithink = hithink or HithinkProvider()
        self.akshare = akshare or AkShareProvider()
        self.eastmoney = eastmoney or EastmoneyProvider()
        self.wind = wind or WindProvider()

    @property
    def data_version(self) -> str:
        # Credential availability changes the route. Keep offline cache entries isolated from keyed runs.
        return (
            f"routed-v1/{self.akshare.data_version}/"
            f"hithink-{int(self.hithink.client.configured)}/eastmoney-{int(self.eastmoney.client.configured)}"
            f"/wind-{int(self.wind.client.configured)}"
        )

    async def get_prices(self, request: ToolRequest) -> ProviderResponse:
        providers = (self.hithink, self.akshare) if self.hithink.client.configured else (self.akshare,)
        return await self._route("get_prices", request, providers)

    async def get_valuation(self, request: ToolRequest) -> ProviderResponse:
        if not self.wind.client.configured:
            return await self._route("get_valuation", request, (self.akshare,))

        primary, industry = await asyncio.gather(
            self._route("get_valuation", request, (self.akshare,)), self._get_wind_valuation(request),
        )
        records = primary.records
        warnings = [*primary.warnings, *industry.warnings]
        if industry.status == "ok":
            eligible = [record for record in industry.records if record.get("record_type") == "industry_valuation"]
            visible, notes = filter_as_of("get_valuation", request, eligible)
            records = [*records, *visible]
            warnings.extend(notes)
        return primary.model_copy(update={
            "records": records, "warnings": warnings,
            "raw_response": {"akshare": primary.raw_response, "wind": industry.raw_response},
        })

    async def _get_wind_valuation(self, request: ToolRequest) -> ProviderResponse:
        try:
            async with asyncio.timeout(WIND_VALUATION_TIMEOUT_SECONDS):
                response = await self.wind.get_valuation(request)
        except (TimeoutError, httpx.TimeoutException):
            return ProviderResponse(
                status="timeout", raw_response=None, warnings=["Wind industry valuation query timed out."],
            )
        except Exception as error:
            return ProviderResponse(
                status="error", raw_response=None,
                warnings=[f"Wind industry valuation query failed ({type(error).__name__})."],
            )
        if response.status in ("ok", "empty") or response.warnings:
            return response
        return response.model_copy(update={"warnings": [f"Wind industry valuation query returned {response.status}."]})

    async def get_market_context(self, request: ToolRequest) -> ProviderResponse:
        if not self.eastmoney.client.configured:
            return await self._route("get_market_context", request, (self.akshare,))

        primary, sector = await asyncio.gather(
            self._route("get_market_context", request, (self.akshare,)), self._get_market_sector(request),
        )
        records = primary.records
        warnings = [*primary.warnings, *sector.warnings]
        if primary.status in ("ok", "conflict") and records and sector.status == "ok":
            eligible = [record for record in sector.records if record.get("record_type") == "sector_context"]
            visible, notes = filter_as_of("get_market_context", request, eligible)
            records = [*records, *visible]
            warnings.extend(notes)
        return primary.model_copy(update={
            "records": records, "warnings": warnings,
            "raw_response": {"akshare": primary.raw_response, "eastmoney": sector.raw_response},
        })

    async def _get_market_sector(self, request: ToolRequest) -> ProviderResponse:
        try:
            async with asyncio.timeout(MARKET_SECTOR_TIMEOUT_SECONDS):
                response = await self.eastmoney.get_market_context(request)
        except (TimeoutError, httpx.TimeoutException):
            return ProviderResponse(
                status="timeout", raw_response=None, warnings=["Eastmoney market sector query timed out."],
            )
        except Exception as error:
            return ProviderResponse(
                status="error", raw_response=None,
                warnings=[f"Eastmoney market sector query failed ({type(error).__name__})."],
            )
        if response.status in ("ok", "empty") or response.warnings:
            return response
        return response.model_copy(update={"warnings": [f"Eastmoney market sector query returned {response.status}."]})

    async def get_financials(self, request: ToolRequest) -> ProviderResponse:
        return await self._route("get_financials", request, (self.akshare, self.eastmoney))

    async def get_news(self, request: ToolRequest) -> ProviderResponse:
        return await self._route("get_news", request, (self.eastmoney, self.akshare))

    async def get_announcements(self, request: ToolRequest) -> ProviderResponse:
        return await self._route("get_announcements", request, (self.eastmoney,))

    async def get_corporate_actions(self, request: ToolRequest) -> ProviderResponse:
        if request.action_type in ("repurchase", "incentive"):
            providers = (self.eastmoney, self.hithink)
        else:
            providers = self._hithink_first()
        return await self._route("get_corporate_actions", request, providers)

    async def get_shareholders(self, request: ToolRequest) -> ProviderResponse:
        return await self._route("get_shareholders", request, (self.eastmoney,))

    async def get_trading_sentiment(self, request: ToolRequest) -> ProviderResponse:
        return await self._route("get_trading_sentiment", request, self._hithink_first())

    async def get_macro_industry(self, request: ToolRequest) -> ProviderResponse:
        return await self._route("get_macro_industry", request, (self.eastmoney,))

    def _hithink_first(self) -> tuple[DataProvider, ...]:
        return (self.hithink, self.eastmoney) if self.hithink.client.configured else (self.eastmoney,)

    @staticmethod
    async def _route(
        tool: ToolName, request: ToolRequest, providers: tuple[DataProvider, ...]
    ) -> ProviderResponse:
        try:
            if request.symbol is not None or tool != "get_macro_industry":
                ashare_symbol(request.symbol or "")
        except ValueError as error:
            return ProviderResponse(status="error", raw_response=None, warnings=[str(error)])

        attempts: list[tuple[ProviderResponse, list[Record], list[Record], list[str]]] = []
        warnings: list[str] = []
        for provider in providers:
            try:
                snapshot = await getattr(provider, tool)(request)
            except Exception as error:
                timed_out = isinstance(error, (TimeoutError, httpx.TimeoutException))
                snapshot = ProviderResponse(
                    source=provider.source, status="timeout" if timed_out else "error", raw_response=None,
                    warnings=[f"{provider.source}/{tool}: request failed ({type(error).__name__})."],
                )
            if snapshot.source is None:
                snapshot = snapshot.model_copy(update={"source": provider.source})
            visible, notes = filter_as_of(tool, request, snapshot.records)
            usable = [row for row in visible if not row.get("values_withheld")]
            if snapshot.status in ("ok", "conflict") and usable:
                return snapshot.model_copy(update={"warnings": warnings + snapshot.warnings})
            attempts.append((snapshot, visible, usable, notes))
            warnings.extend(snapshot.warnings + notes)
            warnings.append(f"{snapshot.source}/{tool}: {snapshot.status}, no complete usable result.")

        selected = max(
            attempts,
            key=lambda attempt: (
                bool(attempt[2]), bool(attempt[1]), attempt[0].status in ("ok", "empty"),
                attempt[0].status != "unavailable",
            ),
        )
        snapshot, visible, _, _ = selected
        status = snapshot.status
        if status in ("ok", "empty", "error", "timeout") and visible:
            status = "ok"
        elif status == "ok" or (status == "conflict" and tool not in ("get_valuation", "get_market_context")):
            status = "empty"
        # The proxy applies and reports the selected snapshot's cutoff once.
        warnings = []
        for attempt in attempts:
            other, _, _, notes = attempt
            warnings.extend(other.warnings)
            if attempt is not selected:
                warnings.extend(notes)
                warnings.append(f"{other.source}/{tool}: {other.status}, no complete usable result.")
        return snapshot.model_copy(update={"status": status, "warnings": warnings})
