"""DeepSeek Chat Completions provider for Inspect, backed by httpx."""

import json
import os
from time import perf_counter
from typing import Any

import httpx
from dotenv import dotenv_values
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelAPI,
    ModelCall,
    ModelCost,
    ModelOutput,
    ModelUsage,
    modelapi,
    set_model_cost,
)
from inspect_ai.model._model_output import as_stop_reason
from inspect_ai.model._registry import modelapi_register
from inspect_ai.tool import ToolCall, ToolChoice, ToolFunction, ToolInfo

from python_agent import DEFAULT_BASE_URL, PRICES, PROJECT_DIR, _token_counts


def _request_message(message: ChatMessage) -> dict[str, Any]:
    result: dict[str, Any] = {"role": message.role, "content": message.text}
    if isinstance(message, ChatMessageAssistant):
        parts = message.content_list
        reasoning = [part.reasoning for part in parts if isinstance(part, ContentReasoning)]
        if reasoning:
            result["reasoning_content"] = "".join(reasoning)
        if not any(isinstance(part, ContentText) for part in parts):
            result["content"] = None
        if message.tool_calls:
            result["tool_calls"] = [
                {"id": call.id, "type": "function", "function": {
                    "name": call.function, "arguments": json.dumps(call.arguments, ensure_ascii=False),
                }}
                for call in message.tool_calls
            ]
    elif isinstance(message, ChatMessageTool):
        result["tool_call_id"] = message.tool_call_id
    return result


def _response_tool_call(call: dict[str, Any]) -> ToolCall:
    function = call["function"]
    raw_arguments = function["arguments"]
    arguments = {}
    parse_error = None
    try:
        parsed = json.loads(raw_arguments)
        if not isinstance(parsed, dict):
            raise ValueError("expected a JSON object")
        arguments = parsed
    except (TypeError, ValueError) as error:
        parse_error = f"Invalid arguments for {function['name']}: {error}"
    return ToolCall(id=call["id"], function=function["name"], arguments=arguments, parse_error=parse_error)


def _model_output(completion: dict[str, Any], model_name: str) -> ModelOutput:
    try:
        model_name = completion.get("model") or model_name
        choice = completion["choices"][0]
        message = choice["message"]
        content: list[ContentReasoning | ContentText] = []
        if message.get("reasoning_content") is not None:
            content.append(ContentReasoning(reasoning=message["reasoning_content"]))
        if message.get("content") is not None:
            content.append(ContentText(text=message["content"]))
        calls = message.get("tool_calls")
        assistant = ChatMessageAssistant(
            content=content, tool_calls=[_response_tool_call(call) for call in calls] if calls is not None else None,
            source="generate", model=model_name,
        )
        reason = as_stop_reason(choice.get("finish_reason"))

        usage = None
        if (raw_usage := completion.get("usage")) is not None:
            counts = _token_counts(raw_usage)
            usage = ModelUsage(
                input_tokens=counts["input"], output_tokens=counts["output"], total_tokens=counts["totalTokens"],
                input_tokens_cache_read=counts["cacheRead"],
                reasoning_tokens=(raw_usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            )
        return ModelOutput(
            model=model_name, choices=[ChatCompletionChoice(message=assistant, stop_reason=reason)],
            usage=usage, response_id=completion.get("id"),
        )
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError("Invalid DeepSeek completion response") from error


@modelapi(name="deepseek")
class DeepSeekAPI(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        env = dotenv_values(PROJECT_DIR / ".env", interpolate=False)
        env.update(os.environ)
        url = ((base_url if base_url is not None else env.get("DEEPSEEK_BASE_URL") or "").strip()
               or DEFAULT_BASE_URL).rstrip("/")
        key = (api_key if api_key is not None else env.get("DEEPSEEK_API_KEY") or "").strip()
        super().__init__(model_name, base_url=url, api_key=key or None, api_key_vars=["DEEPSEEK_API_KEY"], config=config)
        if not self.api_key and transport is None:
            raise ValueError("DEEPSEEK_API_KEY is unset")
        self._client = httpx.AsyncClient(base_url=url, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> tuple[ModelOutput, ModelCall]:
        extra = config.extra_body or {}
        body: dict[str, Any] = {
            "model": self.model_name, "messages": [_request_message(message) for message in input], "stream": False,
        }
        for key in ("temperature", "max_tokens", "top_p"):
            if (value := getattr(config, key)) is not None:
                body[key] = value
        if "thinking" in extra:
            body["thinking"] = extra["thinking"]
        elif config.reasoning_effort is not None:
            body["thinking"] = {"type": "disabled" if config.reasoning_effort in ("none", "off") else "enabled"}
        if "response_format" in extra:
            body["response_format"] = extra["response_format"]
        elif config.response_schema is not None:
            # DeepSeek supports JSON mode without server-side schema enforcement.
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = [
                {"type": "function", "function": tool.model_dump(mode="json", exclude={"options"}, exclude_none=True)}
                for tool in tools
            ]
            if isinstance(tool_choice, ToolFunction):
                body["tool_choice"] = {"type": "function", "function": {"name": tool_choice.name}}
            else:
                body["tool_choice"] = "required" if tool_choice == "any" else tool_choice

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        start = perf_counter()
        response = await self._client.post(
            "chat/completions", headers=headers, json=body, timeout=config.timeout,
        )
        elapsed = perf_counter() - start
        response.raise_for_status()
        completion = response.json()
        output = _model_output(completion, self.model_name)
        return output, ModelCall.create(body, completion, time=elapsed)


def register_deepseek_modelapi() -> None:
    """Select the httpx provider and register its prices with Inspect."""
    # Inspect 0.3.294's lookup takes the first registration with the name
    # "deepseek". Replace the built-in entry, which requires the OpenAI SDK.
    modelapi_register(DeepSeekAPI, "inspect_ai/deepseek")
    for name, (input_rate, output_rate, cache_read_rate) in PRICES.items():
        set_model_cost(f"deepseek/{name}", ModelCost(
            input=input_rate / 1_000, output=output_rate / 1_000, input_cache_read=cache_read_rate / 1_000,
            input_cache_write=0,
        ))


register_deepseek_modelapi()
