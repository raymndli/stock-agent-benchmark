import { Buffer } from "node:buffer";
import { isAbsolute, relative, resolve, sep } from "node:path";

export const MCP_TOOL_PREFIX = "mcp__";
export const PROXY_TOOL_PREFIX = `${MCP_TOOL_PREFIX}stock_eval_proxy__`;
export const STATE_ENTRY_TYPE = "stock-research-state";
export const STATE_MESSAGE_TYPE = "stock-research-context";

export type FetchedToolRecord = {
	toolName: string;
	symbol?: string;
	query?: string;
	asOf?: string;
	startDate?: string;
	endDate?: string;
	status?: string;
	warningsCount?: number;
	timestamp: string;
};

export type StockResearchState = {
	primarySymbol?: string;
	trackedSymbols: string[];
	asOf?: string;
	strictAsOf: boolean;
	fetchedTools: FetchedToolRecord[];
};

type TextBlock = { type: "text"; text: string };
type ImageBlock = { type: "image"; data: string; mimeType: string };
type ContentBlock = TextBlock | ImageBlock;

type ExternalMcpServer = {
	name: string;
	config: {
		type: "http";
		url: string;
		headers: Record<string, string>;
		exposure: "deferred";
		description: string;
		toolExposure?: Record<string, "hidden">;
	};
};

export function buildExternalMcpServers(env: Record<string, string | undefined>): ExternalMcpServer[] {
	if (!["1", "true", "yes", "on"].includes(env.STOCK_ENABLE_EXTERNAL_MCP?.trim().toLowerCase() ?? "")) {
		return [];
	}

	const servers: ExternalMcpServer[] = [];
	const eastmoneyKey = env.EASTMONEY_API_KEY?.trim();
	if (eastmoneyKey) {
		servers.push({
			name: "mx-ds-mcp",
			config: {
				type: "http",
				url: env.EASTMONEY_MCP_URL?.trim() || "https://mxapi.eastmoney.com/mxds/mcp",
				headers: { em_api_key: eastmoneyKey },
				exposure: "deferred",
				description: "东方财富妙想扩展数据：股东与增减持、股权激励、宏观与产业链、条件选股、行业概念聚合、卖方研报线索、港美股与债基。",
				toolExposure: { mx_finance_search_notice: "hidden" },
			},
		});
	}

	const hithinkKey = env.HITHINK_API_KEY?.trim();
	if (hithinkKey) {
		servers.push({
			name: "hithink-finance-a-share",
			config: {
				type: "http",
				url: env.HITHINK_MCP_URL?.trim() || "https://fuyao.aicubes.cn/mcp/a-share",
				headers: { "X-api-key": hithinkKey },
				exposure: "deferred",
				description: "同花顺 A 股特色与盘面数据：龙虎榜、个股异动原因、热股榜与趋势、涨跌停梯队、集合竞价、财务五大能力指标与复权因子。",
				toolExposure: {
					get_a_share_prices_historical: "hidden",
					get_a_share_financials_income_statements: "hidden",
					get_a_share_financials_balance_sheets: "hidden",
					get_a_share_financials_cash_flow_statements: "hidden",
					get_a_share_valuations_snapshot: "hidden",
				},
			},
		});
	}

	const windToken = env.WIND_API_TOKEN?.trim();
	if (windToken) {
		servers.push({
			name: "wind-alice",
			config: {
				type: "http",
				url: env.WIND_MCP_URL?.trim() || "https://mcp.wind.com.cn/vserver_wind_tools/mcp/",
				headers: { Authorization: `Bearer ${windToken}`, "User-Agent": "Pi" },
				exposure: "deferred",
				description: "Wind 机构级数据网关（market_search_tools + market_call_tool）：盈利一致预期、机构持仓与深度基本面。",
			},
		});
	}

	return servers;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isTextBlock(value: unknown): value is TextBlock {
	return isRecord(value) && value.type === "text" && typeof value.text === "string";
}

function isContentBlock(value: unknown): value is ContentBlock {
	return isTextBlock(value) || (isRecord(value) && value.type === "image" &&
		typeof value.data === "string" && typeof value.mimeType === "string");
}

export function normalizeSymbol(raw: string): string {
	const symbol = raw.trim().toUpperCase();
	if (!/^[A-Z0-9]+(?:[.-][A-Z0-9]+)*$/.test(symbol)) {
		throw new Error(`无效的股票代码「${raw}」，请使用类似 600519.SH 或 BRK-B 的格式。`);
	}
	return symbol;
}

export function parseAsOfInstantMs(raw: string): number {
	const invalid = () => new Error(`无效的 as_of「${raw}」，请使用 YYYY-MM-DD 或 ISO 时间戳。`);
	const match = /^(\d{4}-\d{2}-\d{2})(?:[T ]([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d)(?:\.(\d{1,6}))?)?(Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)?)?$/.exec(raw.trim());
	if (!match) throw invalid();

	const [, date, hour, minute, second = "00", fraction = "", offset = "+08:00"] = match;
	const midnight = new Date(`${date}T00:00:00.000Z`);
	// Date.parse normalizes some nonexistent calendar dates, such as February 30.
	if (date.startsWith("0000-") || !Number.isFinite(midnight.getTime()) ||
		midnight.toISOString().slice(0, 10) !== date) {
		throw invalid();
	}
	if (hour === undefined) return Date.parse(`${date}T23:59:59.999+08:00`);

	const milliseconds = fraction.padEnd(3, "0").slice(0, 3);
	return Date.parse(`${date}T${hour}:${minute}:${second}.${milliseconds}${offset}`);
}

export function normalizeAsOf(raw: string): string {
	const asOf = raw.trim();
	parseAsOfInstantMs(asOf);
	return asOf;
}

const shanghaiDateFormat = new Intl.DateTimeFormat("en", {
	timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit",
});

export function shanghaiDateString(date = new Date()): string {
	const { year, month, day } = Object.fromEntries(shanghaiDateFormat.formatToParts(date)
		.map(({ type, value }) => [type, value]));
	return `${year.padStart(4, "0")}-${month}-${day}`;
}

export function isHistoricalAsOf(asOf: string | undefined, now?: Date): boolean {
	return !!asOf && shanghaiDateString(new Date(parseAsOfInstantMs(asOf))) < shanghaiDateString(now);
}

export function createInitialState(env: Record<string, string | undefined>): StockResearchState {
	const primarySymbol = env.STOCK_SYMBOL?.trim() ? normalizeSymbol(env.STOCK_SYMBOL) : undefined;
	const asOf = env.STOCK_AS_OF?.trim() ? normalizeAsOf(env.STOCK_AS_OF) : undefined;
	return {
		primarySymbol,
		trackedSymbols: primarySymbol ? [primarySymbol] : [],
		asOf,
		strictAsOf: !["0", "false", "off", "no"].includes(env.STOCK_STRICT_AS_OF?.trim().toLowerCase() ?? ""),
		fetchedTools: [],
	};
}

function isStockResearchState(value: unknown): value is StockResearchState {
	return isRecord(value) && (value.primarySymbol === undefined || typeof value.primarySymbol === "string") &&
		(value.asOf === undefined || typeof value.asOf === "string") && typeof value.strictAsOf === "boolean" &&
		Array.isArray(value.trackedSymbols) && value.trackedSymbols.every((symbol) => typeof symbol === "string") &&
		Array.isArray(value.fetchedTools) && value.fetchedTools.every((record) =>
			isRecord(record) && typeof record.toolName === "string" && typeof record.timestamp === "string");
}

export function restoreStateFromEntries(
	entries: readonly { type: string; customType?: string; data?: unknown }[],
	fallback: StockResearchState,
): StockResearchState {
	for (let index = entries.length - 1; index >= 0; index--) {
		const { type, customType, data } = entries[index];
		if (type !== "custom" || customType !== STATE_ENTRY_TYPE || !isStockResearchState(data)) continue;
		return {
			...data,
			trackedSymbols: [...data.trackedSymbols],
			fetchedTools: data.fetchedTools.map((record) => ({ ...record })),
		};
	}
	return fallback;
}

export function stateSignature(state: StockResearchState): string {
	return JSON.stringify([state.primarySymbol, state.trackedSymbols, state.asOf, state.strictAsOf]);
}

function formatResearchAnchors(state: StockResearchState): string[] {
	return [
		`主标的：${state.primarySymbol ?? "未设置"}`,
		`跟踪标的：${state.trackedSymbols.join("、") || "无"}`,
		`as_of：${state.asOf ?? "未锁定"}（严格模式${state.strictAsOf ? "开启" : "关闭"}）`,
	];
}

function formatFetchedTool(record: FetchedToolRecord): string {
	const name = record.toolName.startsWith(PROXY_TOOL_PREFIX)
		? record.toolName.slice(PROXY_TOOL_PREFIX.length)
		: record.toolName;
	const parts = [name, record.symbol];
	if (record.query) parts.push(`query=${record.query}`);
	if (record.asOf) parts.push(`as_of=${record.asOf}`);
	if (record.startDate) parts.push(`start_date=${record.startDate}`);
	if (record.endDate) parts.push(`end_date=${record.endDate}`);
	if (record.status) parts.push(`状态=${record.status}`);
	if (record.warningsCount !== undefined) parts.push(`警告=${record.warningsCount} 条`);
	return `- ${parts.filter(Boolean).join(" · ")}`;
}

export function formatStateContextMessage(state: StockResearchState): string {
	return [
		"当前股票研究上下文",
		...formatResearchAnchors(state),
		"近期取数记录（最多 12 条）",
		...state.fetchedTools.slice(-12).map(formatFetchedTool),
		...(state.fetchedTools.length ? [] : ["暂无取数记录。"]),
	].join("\n");
}

export function formatEvidenceSummary(state: StockResearchState): string {
	return [
		"股票研究取数记录",
		...formatResearchAnchors(state),
		`已记录 ${state.fetchedTools.length} 次工具调用。`,
		...state.fetchedTools.map((record) => `${formatFetchedTool(record)} · ${record.timestamp}`),
	].join("\n");
}

export function restoreUntruncatedMcpResult<T>({ toolName, content, structuredContent, details, maxBytes }: {
	toolName: string;
	content: ContentBlock[];
	structuredContent: T;
	details: unknown;
	maxBytes: number;
}): {
	restored: boolean;
	content: ContentBlock[];
	structuredContent: T;
	details: unknown;
	tempFileToCleanup?: string;
} {
	const unchanged = { restored: false, content, structuredContent, details };
	if (!toolName.startsWith(MCP_TOOL_PREFIX) || !isRecord(structuredContent) ||
		!Array.isArray(structuredContent.content) || structuredContent.content.length === 0) {
		return unchanged;
	}

	let restoredContent = structuredContent.content.filter(isContentBlock);
	if (!restoredContent.length) return unchanged;

	const limit = Math.trunc(maxBytes);
	if (limit > 0) {
		let remaining = limit;
		let truncated = false;
		const cappedContent: ContentBlock[] = [];
		for (const block of restoredContent) {
			if (block.type === "image") {
				cappedContent.push(block);
				continue;
			}
			const bytes = Buffer.from(block.text, "utf8");
			if (bytes.length <= remaining) {
				cappedContent.push(block);
				remaining -= bytes.length;
				continue;
			}
			let end = remaining;
			while ((bytes[end] & 0xc0) === 0x80) end--;
			if (end > 0) cappedContent.push({ ...block, text: bytes.toString("utf8", 0, end) });
			remaining = 0;
			truncated = true;
		}
		if (truncated) {
			cappedContent.push({ type: "text", text: `\n[工具结果已截断，文本上限为 ${limit} 个 UTF-8 字节。]` });
		}
		restoredContent = cappedContent;
	}

	const { fullOutputPath, ...rest } = isRecord(details) ? details : {};
	return {
		restored: true,
		content: restoredContent,
		structuredContent,
		details: { ...rest, untruncatedRestored: true },
		...(typeof fullOutputPath === "string" && fullOutputPath ? { tempFileToCleanup: fullOutputPath } : {}),
	};
}

function isBlank(value: unknown): boolean {
	return value === undefined || value === null || (typeof value === "string" && !value.trim());
}

export function applyReadPathGuardrail(input: Record<string, unknown>, cwd: string): { block: true; reason: string } | { block?: never } {
	const denied = { block: true as const, reason: "read 仅允许读取项目 .pi/skills 目录内的文件，且路径不得含有 ..。" };
	const { path } = input;
	if (typeof path !== "string" || !path.trim() || path.includes("\0") ||
		path.split(sep === "\\" ? /[\\/]/ : "/").includes("..")) return denied;

	const skillsRoot = resolve(cwd, ".pi", "skills");
	const fromSkills = relative(skillsRoot, resolve(cwd, path));
	if (!fromSkills || fromSkills === ".." || fromSkills.startsWith(`..${sep}`) || isAbsolute(fromSkills)) return denied;
	return {};
}

export function applyToolCallGuardrail({ toolName, input, state, cwd = process.cwd(), now }: {
	toolName: string;
	input: Record<string, unknown>;
	state: StockResearchState;
	cwd?: string;
	now?: Date;
}): { block: true; reason: string } | { block: false; stateChanged: boolean; autoFilled: string[] } {
	const allowed = { block: false as const, stateChanged: false, autoFilled: [] as string[] };
	if (toolName === "read") {
		const result = applyReadPathGuardrail(input, cwd);
		return result.block ? result : allowed;
	}
	if (!toolName.startsWith(PROXY_TOOL_PREFIX)) {
		if (toolName.startsWith(MCP_TOOL_PREFIX) && state.strictAsOf && isHistoricalAsOf(state.asOf, now)) {
			return {
				block: true,
				reason: `外部实时 MCP 不支持历史时点（PIT）截止 as_of=${state.asOf}。请使用 6 个核心代理工具，或运行 /asof unlock 切换到实时模式。`,
			};
		}
		return allowed;
	}

	const proxyTool = toolName.slice(PROXY_TOOL_PREFIX.length);
	if (proxyTool === "calculate") return allowed;

	if (state.asOf) {
		if (isBlank(input.as_of)) {
			input.as_of = state.asOf;
			allowed.autoFilled.push("as_of");
		} else {
			let requested: number;
			try {
				if (typeof input.as_of !== "string") throw new Error("Expected an ISO string");
				requested = parseAsOfInstantMs(input.as_of);
			} catch {
				return { block: true, reason: `as_of 格式无效。当前锁定 as_of 为 ${state.asOf}。请省略 as_of 以使用锁定值，或传入有效且不晚于该截止时间的 ISO 日期或时间戳。` };
			}
			if (state.strictAsOf && requested > parseAsOfInstantMs(state.asOf)) {
				return { block: true, reason: `请求的 as_of（${input.as_of}）晚于当前锁定的 as_of（${state.asOf}）。请省略 as_of 以使用锁定值，或改用不晚于该截止时间的取数时间。` };
			}
		}
	}

	if (proxyTool !== "get_macro_industry" && isBlank(input.symbol) && state.primarySymbol && state.trackedSymbols.length <= 1) {
		input.symbol = state.primarySymbol;
		allowed.autoFilled.push("symbol");
	}
	if (typeof input.symbol === "string" && input.symbol.trim()) {
		let symbol: string;
		try {
			symbol = normalizeSymbol(input.symbol);
		} catch {
			return allowed;
		}
		if (!state.trackedSymbols.includes(symbol)) {
			state.trackedSymbols.push(symbol);
			state.primarySymbol ??= symbol;
			allowed.stateChanged = true;
		}
	}
	return allowed;
}

export function createFetchedToolRecord({ toolName, input, structuredContent, isError }: {
	toolName: string;
	input: Record<string, unknown>;
	structuredContent?: unknown;
	isError: boolean;
}, timestamp: string): FetchedToolRecord {
	const envelope = isRecord(structuredContent) ? structuredContent : undefined;
	const result = isRecord(envelope?.structuredContent) ? envelope.structuredContent : envelope;
	const record: FetchedToolRecord = { toolName, timestamp };
	const symbol = [input.symbol, input.thscode].find((value) => typeof value === "string" && value.trim());
	if (typeof symbol === "string") record.symbol = symbol.trim().toUpperCase();
	if (typeof input.query === "string" && input.query.trim()) record.query = input.query.trim();
	if (typeof input.as_of === "string") record.asOf = input.as_of;
	if (typeof input.start_date === "string") record.startDate = input.start_date;
	if (typeof input.end_date === "string") record.endDate = input.end_date;
	record.status = typeof result?.status === "string" ? result.status : isError ? "error" : "ok";
	if (Array.isArray(result?.warnings)) record.warningsCount = result.warnings.length;
	return record;
}

function textFromContent(content: unknown): string {
	if (typeof content === "string") return content;
	return Array.isArray(content) ? content.filter(isTextBlock).map((block) => block.text).join("\n") : "";
}

const TOOL_HEADER_KEYS = ["status", "source", "as_of", "warnings", "summary"];

function splitToolText(text: string): { header: string; body: string } {
	if (text.trimStart().startsWith("{")) {
		try {
			const data: unknown = JSON.parse(text, (_key: string, value: unknown, context?: { source?: string }) => {
				// Keep financial numbers verbatim, including integers beyond JS's safe range.
				return typeof value === "number" && context?.source ? JSON.rawJSON(context.source) : value;
			});
			if (isRecord(data)) {
				const header = TOOL_HEADER_KEYS.filter((key) => Object.hasOwn(data, key))
					.map((key) => `${key}: ${JSON.stringify(data[key])}`).join("\n");
				if (header) {
					const body = Object.fromEntries(Object.entries(data).filter(([key]) => !TOOL_HEADER_KEYS.includes(key)));
					return { header: `${header}\n`, body: JSON.stringify(body) };
				}
			}
		} catch {
			// Text from the tool may already be capped or may use the compact format.
		}
	}

	const lines = text.split(/(?<=\n)/);
	let bodyStart = 0;
	let inWarnings = false;
	for (const line of lines) {
		const field = /^(status|source|as_of|warnings|summary)\s*:/i.exec(line)?.[1];
		if (field) inWarnings = field.toLowerCase() === "warnings";
		else if (!(inWarnings && /^\s*-\s/.test(line))) break;
		bodyStart += line.length;
	}
	return { header: text.slice(0, bodyStart), body: text.slice(bodyStart) };
}

export function serializeFinancialConversation(messages: readonly unknown[], options?: { maxToolChars?: number }): string {
	const maxToolChars = Math.max(0, Math.trunc(options?.maxToolChars ?? 12_000));
	const transcript: string[] = [];
	for (const message of messages) {
		if (!isRecord(message)) continue;
		const { role, content } = message;
		if (role === "user") {
			transcript.push(`[用户]\n${textFromContent(content)}`);
		} else if (role === "assistant" && Array.isArray(content)) {
			const parts: string[] = [];
			for (const block of content) {
				if (isTextBlock(block)) parts.push(block.text);
				else if (isRecord(block) && block.type === "toolCall" && typeof block.name === "string") {
					const id = typeof block.id === "string" ? ` #${block.id}` : "";
					parts.push(`[工具调用${id}] ${block.name} ${JSON.stringify(block.arguments ?? {})}`);
				}
			}
			if (parts.length) transcript.push(`[助手]\n${parts.join("\n")}`);
		} else if (role === "toolResult") {
			let text = textFromContent(content);
			if (text.length > maxToolChars) {
				const { header, body } = splitToolText(text);
				const prefix = body.slice(0, maxToolChars).replace(/[\uD800-\uDBFF]$/, "");
				text = header + prefix + (body.length > maxToolChars ? "\n[工具结果正文已截断]" : "");
			}
			const id = typeof message.toolCallId === "string" ? ` #${message.toolCallId}` : "";
			const name = typeof message.toolName === "string" ? ` ${message.toolName}` : "";
			transcript.push(`[工具结果${id}]${name}\n${text}`);
		}
	}
	return transcript.join("\n\n");
}

export function buildFinancialCompactionPrompt(
	conversationText: string,
	previousSummary?: string,
	customInstructions?: string,
): string {
	return [
		`把会话压缩成供后续分析使用的 Markdown「金融研究账本」，按以下五节输出：
1. 研究锚点：主标的、对比标的、研究目标、锁定的 as_of 和口径。
2. 已核验核心数值台账：保留精确数值、原始单位及亿元换算、币种、报告期、累计与单季口径、快照日期和来源。仅记录有证据的数值。
3. 数据异常、冲突与局限：保留警告、缺失项、冲突数值及各自来源，注明尚未核验的内容。
4. 已调用工具与参数清单：保留工具名、symbol、as_of、start_date、end_date 等实际参数和结果状态。
5. 当前追问主线与待核验问题：记录最近追问、已形成的结论及下一步待核验事项。
合并已有账本与本轮新证据，去重并保留仍有效的信息。遇到更新或冲突时记录证据及变化依据。`,
		...(previousSummary?.trim() ? [`<previous_summary>\n${previousSummary}\n</previous_summary>`] : []),
		...(customInstructions?.trim() ? [`<custom_instructions>\n${customInstructions}\n</custom_instructions>`] : []),
		`<conversation>\n${conversationText}\n</conversation>`,
	].join("\n\n");
}

export function parseStockArgs(raw: string): { symbol: string; asOf?: string } {
	const match = /^(\S+)(?:\s+(.+))?$/.exec(raw.trim());
	if (!match) throw new Error("用法：/stock <股票代码> [as_of]");
	const [, symbol, asOf] = match;
	return { symbol: normalizeSymbol(symbol), asOf: asOf === undefined ? undefined : normalizeAsOf(asOf) };
}

export function parseAsOfArgs(raw: string): { action: "show" | "unlock" } | { action: "lock"; asOf: string } {
	const asOf = raw.trim();
	if (!asOf) return { action: "show" };
	if (asOf.toLowerCase() === "unlock") return { action: "unlock" };
	return { action: "lock", asOf: normalizeAsOf(asOf) };
}

export function parseExportReportArgs(raw: string): string | undefined {
	const path = raw.trim();
	if (!path) return undefined;
	const quoted = /^("|')([\s\S]*)\1$/.exec(path);
	if (quoted && !quoted[2].trim()) throw new Error("导出路径不能为空。");
	return quoted ? quoted[2] : path;
}

export function extractLastAssistantMarkdown(entries: readonly { type: string; message?: unknown }[]): string | undefined {
	for (let index = entries.length - 1; index >= 0; index--) {
		const { type, message } = entries[index];
		if (type !== "message" || !isRecord(message) || message.role !== "assistant") continue;
		const markdown = textFromContent(message.content);
		if (markdown.trim()) return markdown;
	}
	return undefined;
}
