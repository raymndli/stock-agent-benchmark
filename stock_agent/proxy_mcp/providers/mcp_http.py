"""Minimal client for the upstream Streamable HTTP MCP endpoints."""

import asyncio
import json
import os
from collections.abc import Callable
from contextlib import suppress

import httpx

from ..schemas import Record
from .base import ProviderResponse, StubProvider

PROTOCOL_VERSION = "2025-11-25"


class McpError(Exception):
    pass


class McpHttpClient:
    def __init__(
        self, url: str, auth_header: str, auth_env: str, *,
        auth_prefix: str = "", timeout: float = 30, transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.url = url
        self.auth_header = auth_header
        self.auth_env = auth_env
        self.auth_prefix = auth_prefix
        self.timeout = timeout
        self.transport = transport

    @property
    def configured(self) -> bool:
        return bool(os.environ.get(self.auth_env, "").strip())

    async def call_tool(self, name: str, arguments: Record) -> Record:
        token = os.environ.get(self.auth_env, "").strip()
        if not token:
            raise McpError(f"{self.auth_env} is unset.")
        if self.auth_prefix and not token.casefold().startswith(self.auth_prefix.casefold()):
            token = f"{self.auth_prefix}{token}"
        async with httpx.AsyncClient(
            timeout=self.timeout, transport=self.transport, follow_redirects=False,
            headers={
                self.auth_header: token,
                "Accept": "application/json, text/event-stream",
            },
        ) as client:
            try:
                async with asyncio.timeout(self.timeout):
                    try:
                        return await self._call_in_session(client, name, arguments)
                    except httpx.HTTPStatusError as error:
                        if error.response.status_code != 404 or "Mcp-Session-Id" not in client.headers:
                            raise
                        del client.headers["Mcp-Session-Id"]
                        del client.headers["MCP-Protocol-Version"]
                        return await self._call_in_session(client, name, arguments)
            finally:
                if "Mcp-Session-Id" in client.headers:
                    with suppress(httpx.HTTPError, TimeoutError):
                        async with asyncio.timeout(1):
                            async with client.stream("DELETE", self.url):
                                pass

    async def _call_in_session(self, client: httpx.AsyncClient, name: str, arguments: Record) -> Record:
        initialized = await self._post(client, "initialize", 1, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "stock-eval-proxy", "version": "0.1.0"},
        })
        version = initialized.get("protocolVersion")
        if version not in (PROTOCOL_VERSION, "2025-06-18", "2025-03-26"):
            raise McpError("MCP server negotiated an unsupported protocol version.")
        client.headers["MCP-Protocol-Version"] = version
        await self._post(client, "notifications/initialized")
        return await self._post(client, "tools/call", 2, {"name": name, "arguments": arguments})

    async def _post(
        self, client: httpx.AsyncClient, method: str, request_id: int | None = None, params: Record | None = None
    ) -> Record:
        message: Record = {"jsonrpc": "2.0", "method": method}
        if request_id is not None:
            message["id"] = request_id
        if params is not None:
            message["params"] = params
        async with client.stream("POST", self.url, json=message) as response:
            response.raise_for_status()
            if method == "initialize" and (session := response.headers.get("Mcp-Session-Id")):
                client.headers["Mcp-Session-Id"] = session
            if request_id is None:
                return {}
            media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if media_type == "text/event-stream":
                envelope = await self._read_sse(response, request_id)
            elif media_type == "application/json":
                await response.aread()
                envelope = response.json()
            else:
                raise McpError("MCP server returned an unsupported content type.")
        if not isinstance(envelope, dict) or envelope.get("jsonrpc") != "2.0" or envelope.get("id") != request_id:
            raise McpError("MCP server returned an invalid JSON-RPC envelope.")
        if "error" in envelope:
            error = envelope["error"]
            code = error.get("code") if isinstance(error, dict) else None
            raise McpError(f"MCP JSON-RPC error ({code if type(code) is int else 'unknown code'}).")
        result = envelope.get("result")
        if not isinstance(result, dict):
            raise McpError("MCP server returned an invalid JSON-RPC result.")
        return result

    @staticmethod
    async def _read_sse(response: httpx.Response, request_id: int) -> object:
        lines: list[str] = []
        async for line in response.aiter_lines():
            if line.startswith("data:"):
                lines.append(line[5:].removeprefix(" "))
            elif not line and lines:
                data = "\n".join(lines)
                lines.clear()
                if not data.strip():
                    continue
                event = json.loads(data)
                if isinstance(event, dict) and event.get("id") == request_id:
                    return event
        raise McpError("MCP event stream ended before the matching JSON-RPC response.")


def _tool_payload(result: Record) -> Record:
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                try:
                    payload = json.loads(item["text"])
                except ValueError:
                    continue
                if isinstance(payload, dict):
                    return payload
    raise McpError("MCP tool response contained no JSON object.")


class McpProvider(StubProvider):
    def __init__(self, client: McpHttpClient):
        self.client = client

    async def _call_tool(
        self, name: str, arguments: Record, normalize: Callable[[Record], list[Record]]
    ) -> ProviderResponse:
        raw: Record | None = None
        if not self.client.configured:
            return ProviderResponse(
                source=self.source, status="unavailable", raw_response=None,
                warnings=[f"{self.source}: {self.client.auth_env} is unset."],
            )
        try:
            raw = await self.client.call_tool(name, arguments)
            if raw.get("isError"):
                raise McpError("MCP tool reported an error.")
            records = normalize(_tool_payload(raw))
            return ProviderResponse(source=self.source, status="ok" if records else "empty", raw_response=raw,
                                    records=records)
        except (TimeoutError, httpx.TimeoutException):
            status, reason = "timeout", "request timed out"
        except httpx.HTTPStatusError as error:
            status, reason = "error", f"HTTP {error.response.status_code}"
        except McpError as error:
            status, reason = "error", str(error)
        except (httpx.HTTPError, ValueError):
            status, reason = "error", "invalid response or transport failure"
        return ProviderResponse(source=self.source, status=status, raw_response=raw,
                                warnings=[f"{self.source}/{name}: {reason}"])
