"""Join Pi prompt results to the persisted events and proxy responses."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path

from pydantic import ValidationError

from eval_runner import add_usage
from pi_agent import TurnResult
from proxy_mcp.model_formatter import format_tool_response_for_model
from proxy_mcp.schemas import ToolResponse

from .loader import CallRecord, Record, RunBundle, _jsonl, _make_call, _name, _object, _pi_calls
from .tool_judge import record_key


def _key_as_lists(parts: tuple) -> list:
    return [_key_as_lists(part) if isinstance(part, tuple) else part for part in parts]


def _key_as_tuples(parts: list) -> tuple:
    return tuple(_key_as_tuples(part) if isinstance(part, list) else part for part in parts)


@dataclass
class SessionCallRecord(CallRecord):
    """A judge call with the natural keys of the rows returned by the proxy."""

    record_pks: list[tuple] = field(default_factory=list)

    def to_dict(self) -> Record:
        data = asdict(self)
        data["record_pks"] = [_key_as_lists(key) for key in self.record_pks]
        return data

    @classmethod
    def from_dict(cls, data: Record) -> "SessionCallRecord":
        return cls(**(data | {"record_pks": [_key_as_tuples(key) for key in data.get("record_pks", [])]}))

    def to_call_record(self) -> CallRecord:
        return CallRecord(**{item.name: getattr(self, item.name) for item in fields(CallRecord)})


@dataclass
class SessionTurnRecord:
    """The output and tool calls belonging to one user prompt."""

    turn_index: int
    prompt: str = ""
    text: str = ""
    calls: list[SessionCallRecord] = field(default_factory=list)
    thinking_blocks: list[Record] = field(default_factory=list)
    usage: Record = field(default_factory=dict)
    compacted: bool = False
    compacted_before: bool = False
    compaction_events: list[Record] = field(default_factory=list)
    stop_reason: str | None = None
    error_message: str | None = None
    disposition: str | None = None
    duration_ms: int = 0

    def to_dict(self) -> Record:
        data = {item.name: getattr(self, item.name) for item in fields(self) if item.name != "calls"}
        return data | {"calls": [call.to_dict() for call in self.calls]}

    @classmethod
    def from_dict(cls, data: Record) -> "SessionTurnRecord":
        return cls(**(data | {"calls": [SessionCallRecord.from_dict(call) for call in data.get("calls", [])]}))


@dataclass
class SessionTrace:
    """Ordered prompt results and session metadata used by the benchmark."""

    case_id: str = ""
    run_id: str = ""
    symbol: str = ""
    as_of: str = ""
    engine: str = "pi"
    tool_mode: str = "6tools"
    turns: list[SessionTurnRecord] = field(default_factory=list)
    metadata: Record = field(default_factory=dict)

    def to_dict(self) -> Record:
        data = {item.name: getattr(self, item.name) for item in fields(self) if item.name != "turns"}
        return data | {"turns": [turn.to_dict() for turn in self.turns]}

    @classmethod
    def from_dict(cls, data: Record) -> "SessionTrace":
        return cls(**(data | {"turns": [SessionTurnRecord.from_dict(turn) for turn in data.get("turns", [])]}))

    def all_calls(self) -> list[SessionCallRecord]:
        return [call for turn in self.turns for call in turn.calls]

    def calls_up_to(self, turn_idx: int) -> list[SessionCallRecord]:
        """Return all calls through the given user turn index, inclusive."""
        return [call for turn in self.turns if turn.turn_index <= turn_idx for call in turn.calls]

    def to_run_bundle(self, turn_idx: int | None = None, symbol: str | None = None) -> RunBundle:
        """Pair the selected turn's answer with all calls and usage through that turn."""
        turns = self.turns if turn_idx is None else [turn for turn in self.turns if turn.turn_index <= turn_idx]
        if turn_idx is not None and (not turns or turns[-1].turn_index != turn_idx):
            raise ValueError(f"No session turn with index {turn_idx}")
        calls = [call.to_call_record() for turn in turns for call in turn.calls]
        usage: Record = {}
        for turn in turns:
            add_usage(usage, turn.usage)
        return RunBundle(
            case_id=self.case_id, run_id=self.run_id,
            symbol=(self.symbol if symbol is None else symbol).strip().upper(),
            as_of=self.as_of, engine=self.engine, tool_mode=self.tool_mode,
            report_text=turns[-1].text if turns else "",
            calls=calls, metadata=self.metadata,
            efficiency_panel={
                "duration_ms": sum(turn.duration_ms for turn in turns),
                "tool_call_count": len(calls),
                "turn_count": len(turns),
                "usage": usage,
                "cost_usd": _object(usage.get("cost")).get("total"),
            },
        )


def save_session_trace(trace: SessionTrace, path: str | Path) -> None:
    """Persist a session trace as UTF-8 JSON."""
    Path(path).write_text(json.dumps(trace.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def load_session_trace(path: str | Path) -> SessionTrace:
    """Read a session trace saved by save_session_trace."""
    with Path(path).open(encoding="utf-8") as stream:
        return SessionTrace.from_dict(json.load(stream))


def extract_record_pks(
    tool_name: str, records: Iterable[Record], symbol: str | None = None, *, arguments: Record | None = None,
) -> list[tuple]:
    """Return distinct, symbol-prefixed natural keys scoped to one tool, in row order."""
    tool_name = _name(tool_name)
    args = arguments or {}
    keys = {}
    for row in records:
        if (key := record_key(tool_name, row, args)) is not None:
            prefix = str(row.get("symbol") or symbol or args.get("symbol") or "").strip().upper()
            keys[(prefix, *key)] = None
    return list(keys)


def _log_rows(path: str | Path | None, run_id: str) -> Iterable[Record]:
    if path is None or not Path(path).is_file():
        return
    for row in _jsonl(Path(path), recover_tail=True):
        if not run_id or row.get("run_id") in (None, run_id):
            yield row


def _saved_call_event(call: Record) -> Record:
    event: Record = {}
    if call.get("tool_call_id") and "result" in call:
        # The RPC aggregate retains the same execution result envelope as the event log.
        parsed, _ = _pi_calls(iter([{
            "type": "tool_execution_end", "toolCallId": call["tool_call_id"],
            "toolName": call.get("tool_name"), "result": call["result"], "isError": call.get("is_error"),
        }]))
        event = parsed[0]
    return event | {
        "tool_call_id": call.get("tool_call_id"), "tool_name": call.get("tool_name"),
        "arguments": call.get("raw_arguments", call.get("args", call.get("arguments"))),
        "model_content": call.get("model_content", call.get("model_text")),
        "status": call.get("status") or event.get("status") or ("error" if call.get("is_error") else None),
        "proxy_tool_call_id": call.get("proxy_tool_call_id") or event.get("proxy_tool_call_id"),
    }


def _make_session_call(event: Record, saved: Record, proxy: Record | None, index: int) -> CallRecord:
    proxy_text = event.get("proxy_text") or ""
    if proxy is not None and proxy_text.startswith("status: "):
        # Format the persisted response because Pi's JSON round-trip can turn
        # whole floats into integers. The loader still checks the structured data.
        try:
            response = ToolResponse.model_validate(proxy.get("filtered_response"))
        except ValidationError:
            pass
        else:
            tool = _name(event.get("tool_name"))
            if format_tool_response_for_model(tool, response) == proxy_text:
                call = _make_call(event | {"proxy_text": None}, saved, proxy, index)
                call.filtered_chars = len(proxy_text)
                if call.model_content is not None:
                    if call.proxy_alignment == "aligned" and proxy_text != call.model_content:
                        call.proxy_alignment = "model_content_differs"
                    call.truncated |= len(call.model_content) < len(proxy_text)
                return call
    return _make_call(event, saved, proxy, index)


def build_session_trace_from_turns(
    turns: Iterable[TurnResult | Record], pi_events_path: str | Path | None = None,
    proxy_trace_path: str | Path | None = None, *, case_id: str = "", run_id: str = "",
    symbol: str = "", as_of: str = "", tool_mode: str = "6tools", metadata: Record | None = None,
) -> SessionTrace:
    """Align chronological prompt results with their Pi events and proxy trace by call ID."""
    pi_calls, _ = _pi_calls(_log_rows(pi_events_path, run_id))
    by_pi_id = {call["tool_call_id"]: call for call in pi_calls}
    proxy_rows = {}
    for row in _log_rows(proxy_trace_path, run_id):
        for key in (row.get("tool_call_id"), row.get("proxy_tool_call_id")):
            if key:
                proxy_rows[key] = row

    session = SessionTrace(case_id=case_id, run_id=run_id, symbol=symbol.strip().upper(), as_of=as_of,
                           tool_mode=tool_mode, metadata=metadata or {})
    turn_fields = {item.name for item in fields(SessionTurnRecord)} - {"calls", "compacted_before"}
    compacted_before = False
    call_idx = 0
    for result in turns:
        data = result if isinstance(result, dict) else vars(result)
        turn = SessionTurnRecord(
            **{key: data[key] for key in turn_fields if key in data},
            compacted_before=data.get("compacted_before", compacted_before),
        )
        for saved in data.get("tool_calls", []):
            event = _saved_call_event(saved)
            logged = by_pi_id.get(saved.get("tool_call_id"), {})
            event.update({
                key: value for key, value in logged.items()
                if value is not None and (key != "response" or value)
            })
            event["turn"] = turn.turn_index
            proxy = proxy_rows.get(event.get("proxy_tool_call_id")) or proxy_rows.get(event.get("tool_call_id"))
            call_idx += 1
            call = _make_session_call(event, saved, proxy, call_idx)
            key_args = call.trace_arguments or _object(call.raw_arguments)
            record_pks = extract_record_pks(
                call.tool_name, call.records, key_args.get("symbol") or session.symbol, arguments=key_args,
            )
            turn.calls.append(SessionCallRecord(**vars(call), record_pks=record_pks))
        session.turns.append(turn)
        compacted_before = compacted_before or turn.compacted_before or turn.compacted
    return session
