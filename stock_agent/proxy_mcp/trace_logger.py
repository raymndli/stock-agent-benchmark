"""Append raw and filtered responses to the same per-call JSONL entry."""

import fcntl
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import JsonValue

from .schemas import ToolName, ToolResponse


class TraceLogger:
    def __init__(self, path: Path):
        self.path = path.resolve()

    def reference(self, tool_call_id: str) -> str:
        return f"{self.path.as_uri()}#tool_call_id={tool_call_id}"

    def append(
        self, tool_name: ToolName, arguments: dict[str, JsonValue], raw_response: JsonValue, response: ToolResponse
    ) -> None:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "tool_name": tool_name,
            "arguments": arguments,
            **response.meta.model_dump(mode="json"),
            "raw_ref": response.raw_ref,
            "raw_response": raw_response,
            "filtered_response": response.model_dump(mode="json"),
        }
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            log.write(line)
            log.flush()
