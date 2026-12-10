"""Inspect model providers and agent bridges for stock evaluations."""

from benchmark_paths import ensure_agent_on_path

ensure_agent_on_path()

from .deepseek_modelapi import DeepSeekAPI, register_deepseek_modelapi
from .llm_proxy import InspectBridgeTransport, LocalOpenAIBridgeServer, dispatch_chat_completions

__all__ = [
    "DeepSeekAPI", "register_deepseek_modelapi", "dispatch_chat_completions",
    "InspectBridgeTransport", "LocalOpenAIBridgeServer",
]
