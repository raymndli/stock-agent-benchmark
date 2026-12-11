"""Normalize the runner's persisted artifacts without replaying any tool calls."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

PREFIX = "mcp__stock_eval_proxy__"
FOUR_TOOLS = ("get_prices", "get_financials", "get_announcements", "get_news")
SIX_TOOLS = (*FOUR_TOOLS, "get_valuation", "get_market_context")
CALCULATOR_TOOLS = frozenset(("calculate",))
NON_DATA_TOOLS = CALCULATOR_TOOLS | {"read"}
PUBLICATION_TOOLS = frozenset(("get_announcements", "get_news"))
STATEMENTS = ("balance", "income", "cashflow")
Record = dict[str, Any]
_EXTRA_KEY_FIELDS = {
    "get_corporate_actions": (
        ("event_date",), ("action_type",), ("title", "ex_date", "dividend_per_share", "cash_per_share", "event_id"),
    ),
    "get_shareholders": (("event_date",), ("report_date",), ("scope",), ("holder_name", "metric")),
    "get_trading_sentiment": (("trade_date",), ("mode",), ("symbol", "reason", "rank")),
    "get_macro_industry": (("period_date",), ("indicator", "metric", "name")),
    "calculate": (("expression",),),
}
EXTRA_DATA_TOOLS = frozenset(_EXTRA_KEY_FIELDS) - CALCULATOR_TOOLS
EXTRA_DATE_FIELDS = ("event_date", "period_date", "trade_date", "report_date", "date")
_GENERIC_KEY_FIELDS = (
    *EXTRA_DATE_FIELDS, "as_of", "published_at", "id", "event_id", "record_id", "symbol", "code",
    "name", "title", "indicator", "metric",
)
_DATE = r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?"
_SYMBOL = r"\b\d{6}\.(?:SH|SZ|BJ)\b"
_TRUNCATION = re.compile(
    r"warning: truncated output|\[Full output:|(?:chars|lines|bytes) truncated|"
    r"trimmed to fit .{0,100}output budget|(?:text|content|response|records) (?:was |were )?truncated|"
    r"publication text was compacted",
    re.I,
)


@dataclass
class CallRecord:
    call_idx: int = 0
    turn: int | None = None
    tool_name: str = ""
    raw_arguments: Any = None
    trace_arguments: Record | None = None
    status: str | None = None
    source: str | None = None
    warnings: list[str] = field(default_factory=list)
    summary: Record | None = None
    records: list[Record] = field(default_factory=list)
    model_content: str | None = None
    filtered_chars: int | None = None
    model_content_chars: int | None = None
    proxy_alignment: str = "aligned"
    truncated: bool = False
    tool_call_id: str | None = None
    proxy_tool_call_id: str | None = None
    raw_response: Any = None
    mock_mode: bool = False


@dataclass
class RunBundle:
    case_id: str = ""
    run_id: str = ""
    symbol: str = ""
    as_of: str = ""
    engine: str = ""
    tool_mode: str = "4tools"
    report_text: str = ""
    calls: list[CallRecord] = field(default_factory=list)
    efficiency_panel: Record = field(default_factory=dict)
    metadata: Record = field(default_factory=dict)


def _jsonl(path: Path, *, recover_tail: bool = False) -> Iterator[Record]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                if recover_tail and not line.endswith("\n"):
                    return
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield row


def load_results_jsonl(path: str | Path) -> list[Record]:
    """Read result rows in file order. A benchmark output directory also works."""
    path = Path(path)
    return list(_jsonl(path / "results.jsonl" if path.is_dir() else path))


def _log_path(row: Record, directory: Path | None, key: str, filename: str) -> Path | None:
    stored = Path(row[key]) if row.get(key) else None
    candidates = []
    if directory is not None:
        candidates.append(directory / "runs" / str(row.get("run_id", "")) / filename)
        if stored is not None and not stored.is_absolute():
            candidates.append(directory / stored)
    if stored is not None:
        candidates.append(stored)
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _name(value: str | None) -> str:
    return (value or "").removeprefix(PREFIX)


def is_extra_data_tool(tool: str) -> bool:
    return bool(tool) and tool not in SIX_TOOLS and tool not in NON_DATA_TOOLS


def _key_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return value


def extra_record_key(tool: str, row: Record, args: Record) -> tuple:
    context = {field: args.get(field) for field in ("expression", "action_type", "scope", "mode")}
    context.update({field: value for field, value in row.items() if value not in (None, "")})
    groups = _EXTRA_KEY_FIELDS.get(tool, ())
    key = tuple(next((_key_value(context[field]) for field in fields if context.get(field) not in (None, "")), None)
                for fields in groups)
    if any(value is not None for value in key):
        return key
    fields = dict.fromkeys((*_GENERIC_KEY_FIELDS, *sorted(
        field for field in row if field.endswith(("_date", "_id", "_name", "_code"))
    )))
    identity = tuple((field, _key_value(row[field])) for field in fields
                     if row.get(field) not in (None, ""))
    return identity or (_key_value(row),)


def _text(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("content")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(block["text"] for block in value
                         if isinstance(block, dict) and isinstance(block.get("text"), str)
                         and block.get("type", "text") == "text")
    return None


def _object(value: Any) -> Record:
    return value if isinstance(value, dict) else {}


def _rows(value: Any) -> list[Record]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _decode(text: str | None) -> Any:
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


def _pi_calls(events: Iterator[Record]) -> tuple[list[Record], Record]:
    calls: dict[str, Record] = {}
    context: Record = {"turn_count": 0}
    for event in events:
        kind = event.get("type")
        if kind == "turn_start":
            context["turn_count"] += 1
        elif kind in ("tool_execution_start", "tool_execution_end"):
            call_id = event.get("toolCallId") or event.get("tool_call_id")
            if not call_id:
                continue
            call = calls.setdefault(call_id, {"tool_call_id": call_id, "turn": context["turn_count"] or None})
            call["tool_name"] = event.get("toolName") or event.get("tool_name") or call.get("tool_name")
            if kind == "tool_execution_start":
                call["arguments"] = event.get("args", event.get("arguments"))
            else:
                result = _object(event.get("result"))
                envelope = _object(result.get("structuredContent"))
                response = _object(envelope.get("structuredContent")) or envelope
                proxy_text = _text(envelope) or _text(result)
                if "status" not in response:
                    response = _object(_decode(proxy_text))
                call.update(response=response, proxy_text=proxy_text,
                            proxy_tool_call_id=_object(response.get("meta")).get("tool_call_id"),
                            status="error" if event.get("isError") else None)
        elif kind == "message_end":
            message = _object(event.get("message"))
            role = message.get("role")
            if role == "toolResult" and (call_id := message.get("toolCallId")):
                call = calls.setdefault(call_id, {"tool_call_id": call_id, "turn": context["turn_count"] or None})
                call.setdefault("tool_name", message.get("toolName"))
                call["model_content"] = _text(message)
            elif role == "user":
                context.setdefault("prompt", _text(message))
            elif role == "assistant":
                context["report_text"] = _text(message)
    return list(calls.values()), context


def _python_calls(events: Iterator[Record]) -> tuple[list[Record], Record]:
    calls = []
    order = {}
    context: Record = {}
    turns = 0
    for event in events:
        kind = event.get("type")
        if isinstance(event.get("turn"), int):
            turns = max(turns, event["turn"])
        if kind in ("session_start", "session_end"):
            context.update(event)
        elif kind == "assistant_message":
            context["report_text"] = event.get("content")
            for call in _rows(event.get("tool_calls")):
                order[(event.get("turn"), call.get("id"))] = len(order)
        elif kind == "tool_execution":
            calls.append(event)
    # Tool events arrive in completion order, while assistant messages preserve request order.
    calls.sort(key=lambda call: (call.get("turn") or 0,
                                 order.get((call.get("turn"), call.get("tool_call_id")), len(order))))
    if "turn_count" not in context:
        context["turn_count"] = turns
    return calls, context


def _make_call(event: Record, logged: Record, trace: Record | None, index: int) -> CallRecord:
    response = _object(event.get("response"))
    filtered = _object(trace.get("filtered_response")) if trace is not None else response
    name = _name(event.get("tool_name") or logged.get("tool_name") or (trace or {}).get("tool_name"))
    model_text = _text(event.get("model_content"))
    proxy_text = event.get("proxy_text")
    proxy_id = event.get("proxy_tool_call_id") or logged.get("proxy_tool_call_id")
    meta = _object(response.get("meta"))
    if not event and not logged:
        alignment = "trace_only"
    elif trace is None:
        alignment = "missing_proxy_trace" if proxy_id or response else "missing_proxy_response"
    elif (_name(trace.get("tool_name")) != name or (response and response != filtered)
          or (proxy_text is not None and response and _decode(proxy_text) != response)
          or (meta.get("run_id") and trace.get("run_id") and meta["run_id"] != trace["run_id"])
          or any(key in trace and trace[key] != value for key, value in meta.items())):
        alignment = "mismatch"
    elif model_text is None:
        alignment = "missing_model_content"
    elif proxy_text is not None and proxy_text != model_text:
        alignment = "model_content_differs"
    else:
        alignment = "aligned"

    warnings = filtered.get("warnings", event.get("warnings", [])) or []
    truncated = bool(
        event.get("truncated") or logged.get("truncated") or _TRUNCATION.search(model_text or "")
        or any(_TRUNCATION.search(warning) for warning in warnings)
        or (proxy_text is not None and model_text is not None and len(model_text) < len(proxy_text))
    )
    filtered_chars = logged.get("filtered_chars", event.get("filtered_chars"))
    if filtered_chars is None and filtered:
        filtered_chars = len(proxy_text) if proxy_text is not None else len(
            json.dumps(filtered, ensure_ascii=False, separators=(",", ":"))
        )
    return CallRecord(
        call_idx=index, turn=event.get("turn"), tool_name=name,
        raw_arguments=event.get("arguments", logged.get("raw_arguments", logged.get("arguments"))),
        trace_arguments=(trace or {}).get("arguments"),
        status=filtered.get("status") or event.get("status") or logged.get("status"),
        source=filtered.get("source") or event.get("source") or logged.get("source"),
        warnings=warnings, summary=filtered.get("summary", event.get("summary")),
        records=_rows(filtered.get("records", event.get("records"))), model_content=model_text,
        filtered_chars=filtered_chars, proxy_alignment=alignment, truncated=truncated,
        model_content_chars=len(model_text) if model_text is not None else None,
        tool_call_id=event.get("tool_call_id") or logged.get("tool_call_id"),
        proxy_tool_call_id=(trace or {}).get("tool_call_id") or proxy_id,
        raw_response=(trace or {}).get("raw_response"),
        mock_mode=bool((trace or {}).get("mock_mode") or event.get("mock_mode") or logged.get("mock_mode")),
    )


def _join_calls(events: list[Record], logged: list[Record], traces: list[Record]) -> list[CallRecord]:
    trace_by_id = {}
    for index, trace in enumerate(traces):
        for key in (trace.get("tool_call_id"), trace.get("proxy_tool_call_id")):
            if key:
                trace_by_id[key] = index
    logged_by_id = {row["tool_call_id"]: row for row in logged if row.get("tool_call_id")}
    event_ids = {event.get("tool_call_id") for event in events}
    events += [row for row in logged if row.get("tool_call_id") and row["tool_call_id"] not in event_ids]
    used = set()
    calls = []
    for event in events:
        saved = logged_by_id.get(event.get("tool_call_id"), {})
        candidates = (event.get("proxy_tool_call_id"), saved.get("proxy_tool_call_id"), event.get("tool_call_id"))
        match = next((trace_by_id[key] for key in candidates if key in trace_by_id
                      and trace_by_id[key] not in used), None)
        if match is not None:
            used.add(match)
        calls.append(_make_call(event, saved, traces[match] if match is not None else None, len(calls) + 1))
    for index, trace in enumerate(traces):
        if index not in used:
            calls.append(_make_call({}, {}, trace, len(calls) + 1))
    return calls


def _mode(value: Any) -> str | None:
    normalized = str(value).lower().replace("-", "").replace("_", "").replace(" ", "")
    if normalized in ("4", "4tools", "four"):
        return "4tools"
    if normalized in ("6", "6tools", "six"):
        return "6tools"
    return None


def load_run_bundle(
    result: Record | str | Path, results_path: str | Path | None = None, *,
    run_id: str | None = None, tool_mode: str | int | None = None,
) -> RunBundle:
    """Load one result row or select a run from a results file by run_id.

    Pass results_path with a row to resolve artifacts after moving the benchmark.
    A multi-run results file requires run_id when passed in place of a row.
    """
    siblings: list[Record] = []
    if not isinstance(result, dict):
        results_path = result
        siblings = load_results_jsonl(result)
        selected = [row for row in siblings if run_id is None or row.get("run_id") == run_id]
        if len(selected) != 1:
            raise ValueError(f"Expected one result for run_id={run_id!r}, found {len(selected)}")
        result = selected[0]

    directory = Path(results_path) if results_path is not None else None
    if directory is not None and directory.is_file():
        directory = directory.parent
    elif directory is not None and directory.suffix == ".jsonl":
        directory = directory.parent

    actual_run = result.get("run_id") or run_id or ""
    pi_path = _log_path(result, directory, "pi_events_path", "pi_events.jsonl")
    python_path = _log_path(result, directory, "agent_events_path", "agent_events.jsonl")
    engine = result.get("engine") or ("python" if python_path or result.get("agent_events_path") else "pi")
    event_path, reader = (python_path, _python_calls) if engine == "python" else (pi_path, _pi_calls)

    def run_rows(path: Path | None) -> Iterator[Record]:
        if path is not None:
            yield from (row for row in _jsonl(path, recover_tail=True)
                        if not actual_run or row.get("run_id") in (None, actual_run))

    events, context = reader(run_rows(event_path))
    traces = list(run_rows(_log_path(result, directory, "proxy_trace_path", "proxy_trace.jsonl")))
    calls = _join_calls(events, _rows(result.get("tool_calls")), traces)
    case_id = result.get("case_id") or ""
    metadata = _object(result.get("metadata"))
    case = _object(result.get("case"))
    prompt = context.get("prompt") or result.get("prompt") or ""
    symbol_match = re.search(_SYMBOL, prompt + " " + case_id.replace("_", "."), re.I)
    date_match = re.search(_DATE, prompt + " " + case_id)
    compact_date = re.search(r"(?:^|[_:])(\d{4})(\d{2})(\d{2})(?:$|[_:])", case_id)
    symbol = result.get("symbol") or case.get("symbol") or context.get("symbol") or metadata.get("symbol")
    as_of = result.get("as_of") or case.get("as_of") or context.get("as_of") or metadata.get("as_of")
    override = _mode(tool_mode)
    if tool_mode is not None and override is None:
        raise ValueError(f"Unknown tool mode {tool_mode!r}")
    mode = override or _mode(result.get("tool_mode")) or _mode(case.get("tool_mode")) or _mode(
        metadata.get("tool_mode")
    ) or _mode(context.get("tool_mode"))
    observed = {call.tool_name for call in calls}
    if not mode and not observed.intersection(SIX_TOOLS[4:]):
        if not siblings and results_path is not None:
            candidate = Path(results_path)
            candidate = candidate / "results.jsonl" if candidate.is_dir() else candidate
            if candidate.is_file():
                siblings = load_results_jsonl(candidate)
        observed.update(_name(call.get("tool_name")) for row in siblings
                        if row.get("engine", engine) == engine for call in _rows(row.get("tool_calls")))
    usage = result.get("usage", context.get("usage")) or {}
    panel = {
        "duration_ms": result.get("duration_ms", context.get("duration_ms")),
        "tool_call_count": result.get("tool_call_count", context.get("tool_call_count",
                                                                   sum(c.proxy_alignment != "trace_only" for c in calls))),
        "turn_count": result.get("turn_count", context.get("turn_count")),
        "usage": usage,
        "cost_usd": result.get("cost_usd", _object(usage.get("cost")).get("total")),
    }
    return RunBundle(
        case_id=case_id, run_id=actual_run,
        symbol=(symbol or (symbol_match.group() if symbol_match else "")).strip().upper(),
        as_of=as_of or (date_match.group() if date_match else "-".join(compact_date.groups()) if compact_date else ""),
        engine=engine, tool_mode=mode or ("6tools" if observed.intersection(SIX_TOOLS[4:]) else "4tools"),
        report_text=result.get("final_answer", result.get("report_text", context.get("report_text"))) or "",
        calls=calls, efficiency_panel=panel, metadata=metadata,
    )


def _json_visible(text: str) -> list[Record]:
    decoded = _decode(text)
    if isinstance(decoded, list):
        return _rows(decoded)
    if isinstance(decoded, dict):
        return _rows(decoded.get("records"))
    # Pi can clip the middle of a one-line JSON result. Retain complete objects
    # on both sides, plus fully visible identifying fields before the cut.
    start = re.search(r'"records"\s*:\s*\[', text)
    if not start:
        return []
    sections = re.split(r"…[\d,]+ chars truncated…|\.\.\.[\d,]+ chars truncated\.\.\.", text[start.end():])
    records = []
    decoder = json.JSONDecoder()
    for index, section in enumerate(sections):
        if index:
            section = re.split(r'\]\s*,\s*"raw_ref"|\[Full output:', section, maxsplit=1)[0]
            # A full record after the omitted region starts after a preceding record boundary.
            boundary = re.search(r'}\s*,\s*(?=\{)', section)
            section = section[boundary.end():] if boundary else ""
        while (section := section.lstrip(" \r\n\t,")).startswith("{"):
            try:
                row, end = decoder.raw_decode(section)
            except ValueError:
                if index == 0:
                    prefix_row = _visible_object_prefix(decoder, section)
                    if prefix_row.get("title") and (prefix_row.get("event_id") or prefix_row.get("url")
                                                   or prefix_row.get("published_at")):
                        records.append(prefix_row)
                break
            records.append(row)
            section = section[end:]
    return records


def _visible_object_prefix(decoder: json.JSONDecoder, section: str) -> Record:
    fields = {}
    remaining = section[1:].lstrip()
    while remaining.startswith('"'):
        try:
            name, offset = decoder.raw_decode(remaining)
            value_text = remaining[offset:].lstrip()
            if not value_text.startswith(":"):
                break
            value_text = value_text[1:].lstrip()
            value, offset = decoder.raw_decode(value_text)
        except ValueError:
            break
        tail = value_text[offset:].lstrip()
        if tail and not tail.startswith(","):
            break
        fields[name] = value
        if not tail:
            break
        remaining = tail[1:].lstrip()
    return fields


def _cell(value: str) -> Any:
    value = value.replace(r"\|", "|").replace(r"\\", "\\")
    parsed = _decode(value)
    return None if value == "-" else parsed if isinstance(parsed, (int, float, dict, list)) else value


def _table_cells(line: str) -> list[Any]:
    return [_cell(cell.strip()) for cell in re.split(r"(?<!\\)\|", line[1:-1])]


def _formatted_records(tool: str, text: str) -> list[Record]:
    body = re.split(r"(?m)^records:\s*\n", text, maxsplit=1)
    if len(body) != 2:
        return []
    body = body[1]
    if tool in PUBLICATION_TOOLS:
        records = []
        for entry in re.split(r"(?m)(?=^\[\d+\] )", body):
            header, _, detail = entry.strip().partition("\n")
            match = re.fullmatch(r"\[\d+\] ([^|]+) \| (.+)", header)
            if not match:
                continue
            published, title = match.groups()
            row = {"published_at": published.strip()}
            parts = re.split(r" \| (?=(?:source|event_id)=)", title)
            row["title"] = parts[0]
            row.update(part.split("=", 1) for part in parts[1:])
            lines = detail.splitlines()
            if lines and re.fullmatch(r"https?://\S+", lines[-1]):
                row["url"] = lines.pop()
            if lines:
                row["summary"] = "\n".join(lines)
            records.append(row)
        return records

    records = []
    headers: list[Any] = []
    statement = ""
    table_records: list[Record] = []
    for line in body.splitlines():
        if line.startswith("### "):
            statement = line[4:].strip()
            headers = []
        elif line.startswith("|") and line.endswith("|"):
            cells = _table_cells(line)
            if not headers:
                headers = cells
                if tool == "get_financials" and cells[0] == "field":
                    table_records = [
                        {"statement": statement, "report_date": str(day).split(" (#")[0]} for day in cells[1:]
                    ]
                    records.extend(table_records)
            elif len(headers) == len(cells) and not all(cell == "---" for cell in cells):
                if tool == "get_financials" and headers[0] == "field":
                    for row, value in zip(table_records, cells[1:]):
                        if value is not None:
                            row[cells[0]] = value
                else:
                    row = dict(zip(headers, cells))
                    if tool == "get_market_context":
                        row.setdefault("record_type", "benchmark_index")
                    records.append(row)
        elif line.startswith("- ") and statement == "industry_benchmark":
            row = {"record_type": "industry_valuation"}
            for part in line[2:].split(" | "):
                key, sep, value = part.partition("=")
                if sep:
                    row[key] = _cell(value.rstrip("%"))
            records.append(row)
        elif line.startswith("- ") and statement == "sector_context":
            name, _, fields = line[2:].partition(" | ")
            match = re.fullmatch(r"(.+) \((.+) to (.+)\)", name)
            if match:
                sector, start, end = match.groups()
                row = {"record_type": "sector_context", "sector_name": sector,
                       "window_start": start, "window_end": end}
                change = re.match(r"period_change_pct=([^%]+)%", fields)
                if change:
                    row["period_change_pct"] = _cell(change.group(1))
                records.append(row)
    return records


def visible_records(call: CallRecord) -> list[Record]:
    """Extract records shown to the model, including complete Pi truncation fragments."""
    if not call.model_content:
        return []
    return _formatted_records(call.tool_name, call.model_content) or _json_visible(call.model_content)
