import assert from "node:assert/strict";
import { access, mkdir, mkdtemp, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { registerHooks } from "node:module";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import {
	applyReadPathGuardrail,
	applyToolCallGuardrail,
	buildExternalMcpServers,
	buildFinancialCompactionPrompt,
	createFetchedToolRecord,
	createInitialState,
	extractLastAssistantMarkdown,
	formatEvidenceSummary,
	formatStateContextMessage,
	isHistoricalAsOf,
	MCP_TOOL_PREFIX,
	normalizeAsOf,
	normalizeSymbol,
	parseAsOfArgs,
	parseAsOfInstantMs,
	parseExportReportArgs,
	parseStockArgs,
	PROXY_TOOL_PREFIX,
	restoreStateFromEntries,
	restoreUntruncatedMcpResult,
	serializeFinancialConversation,
	shanghaiDateString,
	STATE_ENTRY_TYPE,
	STATE_MESSAGE_TYPE,
	stateSignature,
} from "../.pi/extensions/stock-research/core.ts";

const toolName = `${PROXY_TOOL_PREFIX}get_financials`;
const externalToolName = "mcp__mx_ds_mcp__mx_finance_search";
const cutoff = "2024-06-30";
const timestamp = "2024-07-01T00:00:00.000Z";
const initialState = () => createInitialState({ STOCK_SYMBOL: "600519.SH", STOCK_AS_OF: cutoff });
const textBlock = (text) => ({ type: "text", text });

test("Pi extension identifiers and symbol normalization", () => {
	assert.equal(MCP_TOOL_PREFIX, "mcp__");
	assert.equal(PROXY_TOOL_PREFIX, "mcp__stock_eval_proxy__");
	assert.equal(STATE_ENTRY_TYPE, "stock-research-state");
	assert.equal(STATE_MESSAGE_TYPE, "stock-research-context");
	for (const [raw, expected] of [[" 600519.sh ", "600519.SH"], ["brk-b", "BRK-B"], ["a.b-c", "A.B-C"], ["00700", "00700"]]) {
		assert.equal(normalizeSymbol(raw), expected);
	}
	for (const raw of ["", " ", ".SH", "BRK--B", "600519.", "A B", "A/B", "股票"] ) {
		assert.throws(() => normalizeSymbol(raw), /股票代码/);
	}
});

test("external MCP registrations are opt-in and require a nonblank environment credential per server", () => {
	const credentials = {
		EASTMONEY_API_KEY: " eastmoney-fixture ", HITHINK_API_KEY: " hithink-fixture ", WIND_API_TOKEN: " wind-fixture ",
	};
	for (const flag of [undefined, "", "0", "false", "no", "off", "enabled"]) {
		assert.deepEqual(buildExternalMcpServers({ ...credentials, STOCK_ENABLE_EXTERNAL_MCP: flag }), []);
	}
	for (const flag of ["1", "TRUE", "YeS", " ON "]) {
		assert.deepEqual(buildExternalMcpServers({ STOCK_ENABLE_EXTERNAL_MCP: flag }), []);
		assert.equal(buildExternalMcpServers({ ...credentials, STOCK_ENABLE_EXTERNAL_MCP: flag }).length, 3);
	}
	for (const [key, expected] of [
		["EASTMONEY_API_KEY", "mx-ds-mcp"], ["HITHINK_API_KEY", "hithink-finance-a-share"], ["WIND_API_TOKEN", "wind-alice"],
	]) {
		const blankCredentials = Object.fromEntries(Object.keys(credentials).map((name) => [name, " \t "]));
		const servers = buildExternalMcpServers({ ...blankCredentials, STOCK_ENABLE_EXTERNAL_MCP: "1", [key]: credentials[key] });
		assert.deepEqual(servers.map(({ name }) => name), [expected]);
	}

	const servers = buildExternalMcpServers({
		...credentials, STOCK_ENABLE_EXTERNAL_MCP: "on", EASTMONEY_MCP_URL: " https://example.test/eastmoney ", HITHINK_MCP_URL: " ",
	});
	assert.deepEqual(servers.map(({ config }) => config.url), [
		"https://example.test/eastmoney", "https://fuyao.aicubes.cn/mcp/a-share", "https://mcp.wind.com.cn/vserver_wind_tools/mcp/",
	]);
	assert.deepEqual(servers.map(({ config }) => config.headers), [
		{ em_api_key: "eastmoney-fixture" }, { "X-api-key": "hithink-fixture" }, { Authorization: "Bearer wind-fixture", "User-Agent": "Pi" },
	]);
	assert.ok(servers.every(({ config }) => config.type === "http" && config.exposure === "deferred" && config.description));
	assert.deepEqual(servers[0].config.toolExposure, { mx_finance_search_notice: "hidden" });
	assert.deepEqual(servers[1].config.toolExposure, {
		get_a_share_prices_historical: "hidden",
		get_a_share_financials_income_statements: "hidden",
		get_a_share_financials_balance_sheets: "hidden",
		get_a_share_financials_cash_flow_statements: "hidden",
		get_a_share_valuations_snapshot: "hidden",
	});
	assert.equal(servers[2].config.toolExposure, undefined);
	assert.deepEqual(buildExternalMcpServers({
		...credentials, STOCK_ENABLE_EXTERNAL_MCP: "1", HITHINK_MCP_URL: " https://example.test/hithink ", WIND_MCP_URL: " https://example.test/wind ",
	}).map(({ config }) => config.url), [
		"https://mxapi.eastmoney.com/mxds/mcp", "https://example.test/hithink", "https://example.test/wind",
	]);
});

test("as_of dates use Shanghai end of day and timestamps respect their offsets", () => {
	assert.equal(parseAsOfInstantMs(" 2024-06-30 "), Date.UTC(2024, 5, 30, 15, 59, 59, 999));
	assert.equal(parseAsOfInstantMs("2024-02-29T08:30:04.125"), Date.UTC(2024, 1, 29, 0, 30, 4, 125));
	assert.equal(parseAsOfInstantMs("2024-02-29T12:24Z"), Date.UTC(2024, 1, 29, 12, 24));
	assert.equal(parseAsOfInstantMs("2024-06-29T22:30:00-04:00"), Date.UTC(2024, 5, 30, 2, 30));
	assert.equal(parseAsOfInstantMs("2024-06-30 20:30:00.1+05:30"), Date.UTC(2024, 5, 30, 15, 0, 0, 100));
	assert.equal(normalizeAsOf(" 2024-06-30T15:59:59Z "), "2024-06-30T15:59:59Z");
	for (const raw of ["", "June 30", "2024-6-30", "2023-02-29", "2024-02-30", "2024-04-31",
		"2024-13-01", "2024-06-30Z", "2024-06-30T24:00", "2024-06-30T23:60", "2024-06-30T23:59:60Z",
		"2024-06-30T12:00+24:00", "2024-06-30T12:00+08:60", "2024-06-30T12:00garbage"]) {
		assert.throws(() => normalizeAsOf(raw), /无效的 as_of/);
	}
});

test("environment seeds a normalized state with strict mode on by default", () => {
	const empty = createInitialState({ STOCK_SYMBOL: " ", STOCK_AS_OF: " " });
	assert.equal(empty.primarySymbol, undefined);
	assert.equal(empty.asOf, undefined);
	assert.deepEqual(empty.trackedSymbols, []);
	assert.deepEqual(empty.fetchedTools, []);
	assert.equal(empty.strictAsOf, true);
	assert.deepEqual(createInitialState({ STOCK_SYMBOL: " 000858.sz ", STOCK_AS_OF: ` ${cutoff} ` }), {
		primarySymbol: "000858.SZ", trackedSymbols: ["000858.SZ"], asOf: cutoff, strictAsOf: true, fetchedTools: [],
	});
	for (const flag of ["0", "false", " OFF ", "No"]) {
		assert.equal(createInitialState({ STOCK_STRICT_AS_OF: flag }).strictAsOf, false);
	}
	assert.equal(createInitialState({ STOCK_STRICT_AS_OF: "true" }).strictAsOf, true);
});

test("branch restoration selects the newest valid custom entry and preserves its snapshot", () => {
	const fallback = initialState();
	const latest = {
		...fallback, primarySymbol: "000858.SZ", trackedSymbols: ["600519.SH", "000858.SZ"],
		asOf: undefined, strictAsOf: false, fetchedTools: [{ toolName, timestamp, status: "ok" }],
	};
	const entries = [
		{ type: "custom", customType: STATE_ENTRY_TYPE, data: fallback },
		{ type: "custom", customType: STATE_ENTRY_TYPE, data: latest },
		{ type: "custom", customType: STATE_ENTRY_TYPE, data: { trackedSymbols: "invalid" } },
		{ type: "custom", customType: "other-extension", data: fallback },
		{ type: "custom_message", customType: STATE_ENTRY_TYPE, data: fallback },
	];
	const restored = restoreStateFromEntries(entries, fallback);
	assert.deepEqual(restored, latest);
	restored.trackedSymbols.push("BRK-B");
	restored.fetchedTools[0].status = "error";
	assert.deepEqual(latest.trackedSymbols, ["600519.SH", "000858.SZ"]);
	assert.equal(latest.fetchedTools[0].status, "ok");
	assert.deepEqual(restoreStateFromEntries(entries.slice(0, 1), latest), fallback);
	assert.equal(restoreStateFromEntries(entries.slice(2), fallback), fallback);
});

test("the state signature changes with research anchors and ignores fetched evidence", () => {
	const state = initialState();
	const signature = stateSignature(state);
	assert.equal(stateSignature({ ...state, trackedSymbols: [...state.trackedSymbols] }), signature);
	assert.equal(stateSignature({ ...state, fetchedTools: [{ toolName, timestamp }] }), signature);
	for (const change of [
		{ primarySymbol: "000858.SZ" }, { trackedSymbols: ["600519.SH", "000858.SZ"] },
		{ asOf: "2024-06-29" }, { strictAsOf: false },
	]) {
		assert.notEqual(stateSignature({ ...state, ...change }), signature);
	}
});

test("state context shows the last 12 records, while evidence shows the full log", () => {
	const state = initialState();
	assert.match(formatStateContextMessage(state), /暂无取数记录/);
	assert.match(formatEvidenceSummary(state), /已记录 0 次/);
	state.trackedSymbols.push("000858.SZ");
	state.fetchedTools = Array.from({ length: 14 }, (_, index) => ({
		toolName: `${PROXY_TOOL_PREFIX}tool_${String(index).padStart(2, "0")}`,
		symbol: "000858.SZ", asOf: cutoff, startDate: "2024-01-01", endDate: cutoff, status: "ok", warningsCount: 0, timestamp,
	}));
	const context = formatStateContextMessage(state);
	assert.match(context, /主标的：600519\.SH/);
	assert.match(context, /跟踪标的：600519\.SH、000858\.SZ/);
	assert.match(context, /2024-06-30（严格模式开启）/);
	assert.doesNotMatch(context, /tool_00|tool_01|mcp__/);
	assert.equal(context.split("\n").filter((line) => line.startsWith("- ")).length, 12);
	assert.match(context, /tool_13.*start_date=2024-01-01.*end_date=2024-06-30.*状态=ok.*警告=0 条/);
	const summary = formatEvidenceSummary(state);
	assert.match(summary, /已记录 14 次/);
	assert.ok(summary.includes(timestamp));
	assert.match(summary, /tool_00/);
	assert.match(formatEvidenceSummary(createInitialState({ STOCK_STRICT_AS_OF: "false" })), /未锁定（严格模式关闭）/);
});

const longText = "财务快照".repeat(10_000);
const image = { type: "image", data: "AA==", mimeType: "image/png" };
const originalContent = [textBlock("Pi preview")];
const fullOutputPath = "/tmp/pi-stock-research.txt";
const mcpResult = {
	toolName,
	content: originalContent,
	structuredContent: {
		content: [textBlock(`\n${longText}\n`), { type: "text", text: null }, { type: "image", data: "AA==" }, image],
		structuredContent: { status: "ok", warnings: [] },
	},
	details: { fullOutputPath, marker: "kept" },
	maxBytes: 0,
};

test("MCP restoration copies 120 KB verbatim when uncapped and preserves structuredContent", () => {
	assert.equal(Buffer.byteLength(longText), 120_000);
	for (const [name, maxBytes] of [[toolName, 0], [toolName, -5], [externalToolName, 0]]) {
		const restored = restoreUntruncatedMcpResult({ ...mcpResult, toolName: name, maxBytes });
		assert.equal(restored.restored, true);
		assert.deepEqual(restored.content, [textBlock(`\n${longText}\n`), image]);
		assert.equal(restored.structuredContent, mcpResult.structuredContent);
		assert.equal(restored.tempFileToCleanup, fullOutputPath);
		assert.deepEqual(restored.details, { marker: "kept", untruncatedRestored: true });
		assert.equal(mcpResult.details.fullOutputPath, fullOutputPath);
	}
});

test("MCP text caps keep a UTF-8 prefix across blocks, retaining images separately", () => {
	const capped = restoreUntruncatedMcpResult({ ...mcpResult, maxBytes: 20_003 });
	assert.equal(capped.structuredContent, mcpResult.structuredContent);
	assert.equal(Buffer.byteLength(capped.content[0].text), 20_002);
	assert.ok(mcpResult.structuredContent.content[0].text.startsWith(capped.content[0].text));
	assert.equal(capped.content[1], image);
	assert.match(capped.content[2].text, /已截断.*20003.*UTF-8/);
	assert.doesNotMatch(capped.content[0].text, /\uFFFD/);

	const structuredContent = { content: [textBlock("元"), image, textBlock("📈一"), textBlock("尾")] };
	const split = restoreUntruncatedMcpResult({ ...mcpResult, structuredContent, maxBytes: 8 });
	assert.deepEqual(split.content.slice(0, -1), [textBlock("元"), image, textBlock("📈")]);
	assert.match(split.content.at(-1).text, /已截断/);
	const exact = restoreUntruncatedMcpResult({ ...mcpResult, structuredContent, maxBytes: 13 });
	assert.deepEqual(exact.content, structuredContent.content);
});

test("non-MCP results and unusable structured MCP content are left untouched", () => {
	for (const input of [
		{ ...mcpResult, toolName: "read" }, { ...mcpResult, toolName: "tool_search" }, { ...mcpResult, structuredContent: undefined },
		{ ...mcpResult, structuredContent: null }, { ...mcpResult, structuredContent: { content: [] } },
		{ ...mcpResult, structuredContent: { content: [{ type: "text", text: 123 }, null] } },
		{ ...mcpResult, structuredContent: { content: "invalid" } },
	]) {
		const result = restoreUntruncatedMcpResult(input);
		assert.equal(result.restored, false);
		assert.equal(result.content, input.content);
		assert.equal(result.structuredContent, input.structuredContent);
		assert.equal(result.details, input.details);
		assert.equal(result.tempFileToCleanup, undefined);
	}
});

test("read accepts only paths strictly inside the project skills directory", () => {
	const cwd = resolve("project");
	const path = ".pi/skills/comprehensive-stock-report/SKILL.md";
	assert.deepEqual(applyReadPathGuardrail({ path }, cwd), {});
	assert.deepEqual(applyReadPathGuardrail({ path: resolve(cwd, path) }, cwd), {});
	assert.equal(applyToolCallGuardrail({ toolName: "read", input: { path }, cwd, state: initialState() }).block, false);
	for (const path of [undefined, null, 123, "", " \t ", ".env", "../.env", ".pi/mcp.json", "/etc/passwd",
		".pi/skills", ".pi/skills/../mcp.json", ".pi/skills/../skills/SKILL.md", ".pi/skills-other/SKILL.md", ".pi/skills/test\0"]) {
		const blocked = applyReadPathGuardrail({ path }, cwd);
		assert.equal(blocked.block, true, String(path));
		assert.match(blocked.reason, /\.pi\/skills/);
		assert.deepEqual(applyToolCallGuardrail({ toolName: "read", input: { path }, cwd, state: initialState() }), blocked);
	}
});

test("external real-time MCPs are blocked only for a strict historical Shanghai date", () => {
	const now = new Date("2024-06-30T16:00:00.000Z");
	assert.equal(shanghaiDateString(new Date(now.getTime() - 1)), "2024-06-30");
	assert.equal(shanghaiDateString(now), "2024-07-01");
	assert.equal(isHistoricalAsOf(cutoff, now), true);
	assert.equal(isHistoricalAsOf("2024-07-01T00:59:59+09:00", now), true);
	assert.equal(isHistoricalAsOf("2024-06-30T16:00:00Z", now), false);
	assert.equal(isHistoricalAsOf(undefined, now), false);

	const state = initialState();
	const input = { symbol: "000858.SZ", as_of: "vendor-parameter" };
	const result = applyToolCallGuardrail({ toolName: externalToolName, input, state, now });
	assert.equal(result.block, true);
	assert.match(result.reason, /外部实时 MCP.*PIT.*as_of=2024-06-30.*6 个核心代理工具.*\/asof unlock/);
	for (const patch of [{ asOf: "2024-07-01" }, { asOf: "2024-07-02" }, { asOf: undefined }, { strictAsOf: false }]) {
		assert.deepEqual(applyToolCallGuardrail({ toolName: externalToolName, input, state: { ...state, ...patch }, now }), {
			block: false, stateChanged: false, autoFilled: [],
		});
	}
	assert.deepEqual(input, { symbol: "000858.SZ", as_of: "vendor-parameter" });
	assert.deepEqual(state, initialState());
});

test("PIT fills missing inputs in place for one stock and leaves tool_search alone", () => {
	const state = initialState();
	for (const input of [{}, { as_of: "   ", symbol: " " }, { as_of: null, symbol: null }]) {
		assert.deepEqual(applyToolCallGuardrail({ toolName, input, state }), {
			block: false, stateChanged: false, autoFilled: ["as_of", "symbol"],
		});
		assert.deepEqual(input, { as_of: cutoff, symbol: "600519.SH" });
	}
	const input = { as_of: "invalid", symbol: "000858.SZ" };
	assert.equal(applyToolCallGuardrail({ toolName: "tool_search", input, state }).block, false);
	assert.deepEqual(input, { as_of: "invalid", symbol: "000858.SZ" });
	assert.deepEqual(state, initialState());
});

test("PIT blocks invalid and future as_of values according to the locked instant", () => {
	const state = initialState();
	for (const as_of of ["2024-07-01", "2024-06-30T16:00:00Z", "2024-02-30", 20240630, false]) {
		const input = { as_of, symbol: "000858.SZ" };
		const result = applyToolCallGuardrail({ toolName, input, state });
		assert.equal(result.block, true);
		assert.match(result.reason, /2024-06-30.*省略 as_of.*截止时间/);
		assert.deepEqual(state, initialState());
	}
	for (const as_of of ["2024-06-29", "2024-06-30T15:59:59.999Z", "2024-07-01T00:59:59.999+09:00"]) {
		assert.equal(applyToolCallGuardrail({ toolName, input: { as_of }, state }).block, false);
	}
	state.strictAsOf = false;
	assert.equal(applyToolCallGuardrail({ toolName, input: { as_of: "2024-07-01" }, state }).block, false);
	assert.equal(applyToolCallGuardrail({ toolName, input: { as_of: "tomorrow" }, state }).block, true);
});

test("The calculator skips PIT defaults and macro queries keep optional symbols unset", () => {
	const state = initialState();
	const math = { expression: "0.1 + 0.2" };
	const macro = { query: "GDP growth" };
	assert.deepEqual(applyToolCallGuardrail({ toolName: `${PROXY_TOOL_PREFIX}calculate`, input: math, state }), {
		block: false, stateChanged: false, autoFilled: [],
	});
	assert.deepEqual(math, { expression: "0.1 + 0.2" });
	assert.deepEqual(applyToolCallGuardrail({ toolName: `${PROXY_TOOL_PREFIX}get_macro_industry`, input: macro, state }), {
		block: false, stateChanged: false, autoFilled: ["as_of"],
	});
	assert.deepEqual(macro, { query: "GDP growth", as_of: cutoff });
});

test("PIT tracks comparison symbols, keeps the cutoff, and stops defaulting the symbol", () => {
	const state = initialState();
	const input = { symbol: " 000858.sz " };
	assert.deepEqual(applyToolCallGuardrail({ toolName, input, state }), {
		block: false, stateChanged: true, autoFilled: ["as_of"],
	});
	assert.deepEqual(state.trackedSymbols, ["600519.SH", "000858.SZ"]);
	assert.equal(state.primarySymbol, "600519.SH");
	assert.equal(state.asOf, cutoff);
	assert.equal(input.as_of, cutoff);
	assert.equal(applyToolCallGuardrail({ toolName, input, state }).stateChanged, false);
	const missingSymbol = {};
	applyToolCallGuardrail({ toolName, input: missingSymbol, state });
	assert.deepEqual(missingSymbol, { as_of: cutoff });
	const unlocked = createInitialState({});
	assert.equal(applyToolCallGuardrail({ toolName, input: { symbol: "bad!" }, state: unlocked }).stateChanged, false);
	assert.equal(applyToolCallGuardrail({ toolName, input: { symbol: "brk-b" }, state: unlocked }).stateChanged, true);
	assert.equal(unlocked.primarySymbol, "BRK-B");
	assert.deepEqual(unlocked.trackedSymbols, ["BRK-B"]);
});

test("fetched evidence records normalized symbols, input dates, and nested MCP status and warnings", () => {
	const event = {
		toolName, input: { symbol: " 000858.sz ", as_of: cutoff, start_date: "2024-01-01", end_date: cutoff },
		structuredContent: { status: "outer", structuredContent: { status: "partial", warnings: ["warn 1", "warn 2"] } },
		isError: false,
	};
	assert.deepEqual(createFetchedToolRecord(event, timestamp), {
		toolName, symbol: "000858.SZ", asOf: cutoff, startDate: "2024-01-01", endDate: cutoff,
		status: "partial", warningsCount: 2, timestamp,
	});
	assert.deepEqual(createFetchedToolRecord({ ...event, input: {}, structuredContent: { status: "ok", warnings: [] } }, timestamp), {
		toolName, timestamp, status: "ok", warningsCount: 0,
	});
	assert.deepEqual(createFetchedToolRecord({ toolName, input: {}, isError: true }, timestamp), {
		toolName, timestamp, status: "error",
	});
});

test("external evidence retains thscode and query with a default result status", () => {
	const record = createFetchedToolRecord({
		toolName: externalToolName, input: { symbol: " ", thscode: " 000858.sz ", query: " 近一年股东变化 " }, isError: false,
	}, timestamp);
	assert.deepEqual(record, { toolName: externalToolName, symbol: "000858.SZ", query: "近一年股东变化", timestamp, status: "ok" });
	assert.match(formatEvidenceSummary({ ...initialState(), fetchedTools: [record] }), /000858\.SZ.*query=近一年股东变化.*状态=ok/);
	assert.deepEqual(createFetchedToolRecord({ toolName: externalToolName, input: { query: "MiXeD case" }, isError: true }, timestamp), {
		toolName: externalToolName, query: "MiXeD case", timestamp, status: "error",
	});
});

test("extension hooks register, guard, and restore external MCPs and verify real skill paths", async (t) => {
	// The extension loader supplies these Pi modules in production.
	const hooks = registerHooks({
		resolve(specifier, context, nextResolve) {
			if (specifier === "@earendil-works/pi-ai") {
				return { url: "data:text/javascript,export const uuidv7 = () => 'fixture'", shortCircuit: true };
			}
			if (specifier === "@earendil-works/pi-coding-agent") {
				return { url: "data:text/javascript,export const convertToLlm = (messages) => messages", shortCircuit: true };
			}
			return nextResolve(specifier, context);
		},
	});
	const { default: extension } = await import("../.pi/extensions/stock-research/index.ts")
		.finally(() => hooks.deregister());
	const env = { STOCK_ENABLE_EXTERNAL_MCP: "1", EASTMONEY_API_KEY: "fixture", STOCK_AS_OF: cutoff };
	const handlers = new Map();
	const entries = [];
	const registrations = [];
	const mock = {
		on: (name, handler) => handlers.set(name, handler),
		appendEntry: (type, data) => entries.push({ type, data }),
		registerCommand() {},
	};
	const previousEnv = process.env;
	try {
		process.env = env;
		extension(mock);
		extension({ ...mock, registerMcpServer: (name, config) => registrations.push({ name, config }) });
	} finally {
		process.env = previousEnv;
	}
	assert.deepEqual(registrations, buildExternalMcpServers(env));

	const cwd = await mkdtemp(join(tmpdir(), "stock-research-hooks-"));
	t.after(() => rm(cwd, { recursive: true, force: true }));
	const ctx = { cwd };
	const skills = join(cwd, ".pi", "skills");
	const skill = join(skills, "comprehensive-stock-report", "SKILL.md");
	const outside = join(cwd, "outside.txt");
	await mkdir(join(skills, "comprehensive-stock-report"), { recursive: true });
	await writeFile(skill, "inside");
	await writeFile(outside, "outside");
	await symlink(skill, join(skills, "safe.md"), "file");
	await symlink(outside, join(skills, "escape.md"), "file");
	await symlink(cwd, join(skills, "escape-dir"), "dir");

	const toolCall = handlers.get("tool_call");
	const input = { path: ".pi/skills/safe.md" };
	assert.equal(await toolCall({ toolName: "read", input }, ctx), undefined);
	assert.equal(input.path, await realpath(skill));
	for (const path of [".pi/skills/escape.md", ".pi/skills/escape-dir/outside.txt", ".pi/skills/missing.md", "outside.txt"]) {
		assert.equal((await toolCall({ toolName: "read", input: { path } }, ctx)).block, true, path);
	}
	assert.equal((await toolCall({ toolName: externalToolName, input: {} }, ctx)).block, true);
	assert.equal(await toolCall({ toolName: "tool_search", input: {} }, ctx), undefined);

	const fullOutputPath = join(cwd, "mcp-output.txt");
	await writeFile(fullOutputPath, longText);
	const toolResult = handlers.get("tool_result");
	assert.equal(await toolResult({ ...mcpResult, toolName: "tool_search" }), undefined);
	assert.equal(entries.length, 0);
	const event = {
		...mcpResult, toolName: externalToolName, input: { query: "股东变化" }, isError: false, details: { fullOutputPath },
	};
	let pendingResult;
	try {
		process.env = env;
		pendingResult = toolResult(event);
	} finally {
		process.env = previousEnv;
	}
	const restored = await pendingResult;
	assert.deepEqual(restored.content, [textBlock(`\n${longText}\n`), image]);
	assert.deepEqual(restored.details, { untruncatedRestored: true });
	assert.equal(entries.length, 1);
	assert.equal(entries[0].type, STATE_ENTRY_TYPE);
	assert.deepEqual(entries[0].data.fetchedTools, [{
		toolName: externalToolName, query: "股东变化", status: "ok", warningsCount: 0,
		timestamp: entries[0].data.fetchedTools[0].timestamp,
	}]);
	await assert.rejects(access(fullOutputPath), { code: "ENOENT" });
});

test("compaction serializes the exchange and keeps 12,000 characters of tool body plus its header", () => {
	const header = `status: ok\nsource: provider\nas_of: ${cutoff}\nwarnings:\n- 缺失同期值\nsummary: 营收 99.01 亿元\n`;
	const body = `records:\n${"甲".repeat(2_200)}精确数字123.456${"乙".repeat(9_500)}保留至此${"丙".repeat(2_000)}应被截断`;
	const messages = [
		{ role: "user", content: "比较今年营收" },
		{ role: "user", content: [textBlock("保留原始单位"), image] },
		{ role: "assistant", content: [textBlock("先核验"), { type: "thinking", thinking: "private thinking" },
			{ type: "toolCall", id: "call-1", name: toolName, arguments: { symbol: "600519.SH", as_of: cutoff } }] },
		{ role: "toolResult", toolName, toolCallId: "call-1", content: [textBlock(header + body), image] },
	];
	const transcript = serializeFinancialConversation(messages);
	for (const line of ["比较今年营收", "保留原始单位", "先核验", "[工具调用 #call-1]", "[工具结果 #call-1]",
		`"as_of":"${cutoff}"`, header + body.slice(0, 12_000), "精确数字123.456", "保留至此", "正文已截断"]) {
		assert.ok(transcript.includes(line), line.slice(0, 100));
	}
	assert.doesNotMatch(transcript, /private thinking|应被截断|AA==/);
	const short = serializeFinancialConversation(messages, { maxToolChars: 15 });
	assert.ok(short.includes(header + body.slice(0, 15) + "\n[工具结果正文已截断]"));
	assert.doesNotMatch(short, /精确数字/);
});

test("JSON tool results retain header fields and exact large numbers on compaction", () => {
	const summary = '{"assets":1234567890123456789,"ratio":1.2300}';
	const json = `{"status":"ok","source":"provider","as_of":"${cutoff}","summary":${summary},"warnings":["缺失"],"records":[1234567890123456789,"${"甲".repeat(1_000)}"]}`;
	const messages = [{ role: "toolResult", toolName, content: [textBlock(json)] }];
	const capped = serializeFinancialConversation(messages, { maxToolChars: 50 });
	assert.match(capped, /status: "ok"\nsource: "provider"\nas_of: "2024-06-30"\nwarnings: \["缺失"\]/);
	assert.ok(capped.includes(`summary: ${summary}\n{"records":[1234567890123456789,`));
	assert.match(capped, /正文已截断/);
	assert.ok(serializeFinancialConversation(messages).endsWith(json));
});

test("compaction prompt includes all ledger sections, prior evidence and current instructions", () => {
	const prompt = buildFinancialCompactionPrompt("最新营业收入 123.456 元", "上轮已核验数据", "关注业绩预告");
	for (const section of ["金融研究账本", "1. 研究锚点", "2. 已核验核心数值台账", "3. 数据异常、冲突与局限",
		"4. 已调用工具与参数清单", "5. 当前追问主线与待核验问题", "精确数值", "原始单位及亿元换算", "报告期",
		"累计与单季口径", "快照日期", "合并已有账本", "上轮已核验数据", "关注业绩预告", "最新营业收入 123.456 元"]) {
		assert.ok(prompt.includes(section), section);
	}
	assert.doesNotMatch(buildFinancialCompactionPrompt("新会话"), /previous_summary|custom_instructions/);
});

test("slash arguments support optional cutoffs, unlock, and Markdown paths with spaces", () => {
	assert.deepEqual(parseStockArgs(" 000858.sz "), { symbol: "000858.SZ", asOf: undefined });
	assert.deepEqual(parseStockArgs(`600519.sh\t${cutoff}`), { symbol: "600519.SH", asOf: cutoff });
	assert.equal(parseStockArgs("600519.sh 2024-06-30 12:30:00+08:00").asOf, "2024-06-30 12:30:00+08:00");
	assert.throws(() => parseStockArgs("  "), /用法/);
	assert.throws(() => parseStockArgs("600519.sh 2024-06-31"), /无效的 as_of/);
	assert.throws(() => parseStockArgs("A/SH"), /股票代码/);
	assert.deepEqual(parseAsOfArgs(" "), { action: "show" });
	assert.deepEqual(parseAsOfArgs(" UNLOCK "), { action: "unlock" });
	assert.deepEqual(parseAsOfArgs(` ${cutoff} `), { action: "lock", asOf: cutoff });
	assert.throws(() => parseAsOfArgs("tomorrow"), /无效的 as_of/);
	assert.equal(parseExportReportArgs(" \t "), undefined);
	assert.equal(parseExportReportArgs(" reports/白酒 报告.md "), "reports/白酒 报告.md");
	assert.equal(parseExportReportArgs(' "reports/白酒 报告.md" '), "reports/白酒 报告.md");
	assert.equal(parseExportReportArgs("'report.md'"), "report.md");
	assert.throws(() => parseExportReportArgs('""'), /导出路径/);
});

test("report export finds the latest non-empty assistant Markdown on the branch", () => {
	const entries = [
		{ type: "message", message: { role: "assistant", content: [textBlock("# Earlier")] } },
		{ type: "message", message: { role: "assistant", content: [textBlock("# 报告"), image, textBlock("\n- 营收\n")] } },
		{ type: "message", message: { role: "assistant", content: [{ type: "toolCall" }, textBlock("  ")] } },
		{ type: "message", message: { role: "toolResult", content: [textBlock("tool output")] } },
		{ type: "message", message: { role: "user", content: "Next question" } },
		{ type: "custom", message: { role: "assistant", content: "Not a message entry" } },
	];
	assert.equal(extractLastAssistantMarkdown(entries), "# 报告\n\n- 营收\n");
	assert.equal(extractLastAssistantMarkdown(entries.slice(2)), undefined);
	assert.equal(extractLastAssistantMarkdown([]), undefined);
});
