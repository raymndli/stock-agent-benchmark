import { mkdir, realpath, unlink, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { uuidv7 } from "@earendil-works/pi-ai";
import { convertToLlm, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";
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
	MCP_TOOL_PREFIX,
	parseAsOfArgs,
	parseExportReportArgs,
	parseStockArgs,
	restoreStateFromEntries,
	restoreUntruncatedMcpResult,
	serializeFinancialConversation,
	STATE_ENTRY_TYPE,
	STATE_MESSAGE_TYPE,
	stateSignature,
} from "./core.ts";

export default function (pi: ExtensionAPI) {
	if (typeof pi.registerMcpServer === "function") {
		for (const { name, config } of buildExternalMcpServers(process.env)) {
			pi.registerMcpServer(name, config as any);
		}
	}

	let state = createInitialState(process.env);
	let lastInjectedSignature: string | undefined;

	function restoreState(_event: unknown, ctx: ExtensionContext) {
		state = restoreStateFromEntries(ctx.sessionManager.getBranch(), createInitialState(process.env));
		lastInjectedSignature = undefined;
	}

	function persistState() {
		pi.appendEntry(STATE_ENTRY_TYPE, {
			...state,
			trackedSymbols: [...state.trackedSymbols],
			fetchedTools: [...state.fetchedTools],
		});
	}

	function stateMessage() {
		return { customType: STATE_MESSAGE_TYPE, content: formatStateContextMessage(state), display: false };
	}

	function cutoffNote() {
		return `as_of：${state.asOf ?? "未锁定"}（严格模式${state.strictAsOf ? "开启" : "关闭"}）`;
	}

	// Pi 1.6 emits session_start for switches as well (reason: new or resume).
	pi.on("session_start", restoreState);
	pi.on("session_tree", restoreState);

	pi.on("before_agent_start", () => {
		if (!state.primarySymbol && !state.asOf) return;
		const signature = stateSignature(state);
		if (signature === lastInjectedSignature) return;
		lastInjectedSignature = signature;
		return { message: stateMessage() };
	});

	pi.on("tool_call", async (event, ctx) => {
		if (event.toolName !== "read" && !event.toolName.startsWith(MCP_TOOL_PREFIX)) return;
		const input = event.input as Record<string, unknown>;
		const result = applyToolCallGuardrail({
			toolName: event.toolName,
			input,
			state,
			cwd: ctx.cwd,
		});
		if (result.block) return result;
		if (event.toolName === "read") {
			try {
				const cwd = await realpath(ctx.cwd);
				const path = await realpath(resolve(cwd, input.path as string));
				const target = applyReadPathGuardrail({ path }, cwd);
				if (target.block) return target;
				// Pi normalizes these spaces even in absolute paths. Use only the verified spelling.
				if (/[\u00A0\u2000-\u200A\u202F\u205F\u3000]/u.test(path)) {
					return { block: true, reason: "read 无法验证包含特殊空格的路径，请使用普通空格命名。" };
				}
				input.path = path;
			} catch {
				return { block: true, reason: "read 无法确认目标文件位于项目 .pi/skills 目录内。" };
			}
		}
		if (result.stateChanged) persistState();
	});

	pi.on("tool_result", async (event) => {
		if (!event.toolName.startsWith(MCP_TOOL_PREFIX)) return;
		state.fetchedTools.push(createFetchedToolRecord(event, new Date().toISOString()));
		persistState();

		const restored = restoreUntruncatedMcpResult({
			toolName: event.toolName,
			content: event.content,
			structuredContent: event.structuredContent,
			details: event.details,
			maxBytes: Math.max(0, Number(process.env.STOCK_PI_MAX_TOOL_BYTES) || 0),
		});
		if (!restored.restored) return;
		if (restored.tempFileToCleanup) await unlink(restored.tempFileToCleanup).catch(() => undefined);
		return { content: restored.content, structuredContent: restored.structuredContent, details: restored.details };
	});

	pi.on("session_before_compact", async (event, ctx) => {
		if (process.env.STOCK_DISABLE_COMPACTION === "1" && event.reason === "threshold") {
			return { cancel: true };
		}

		try {
			const model = ctx.model ?? ctx.modelRegistry.find("deepseek", "deepseek-flash");
			if (!model) return;
			const { preparation, customInstructions, signal } = event;
			const { messagesToSummarize, turnPrefixMessages, previousSummary, firstKeptEntryId, tokensBefore } = preparation;
			const messages = convertToLlm([...messagesToSummarize, ...turnPrefixMessages]);
			const prompt = buildFinancialCompactionPrompt(serializeFinancialConversation(messages), previousSummary, customInstructions);
			const details = { financialLedger: true, asOf: state.asOf, trackedSymbols: [...state.trackedSymbols] };
			const response = await ctx.modelRegistry.complete(model, {
				messages: [{ role: "user", content: [{ type: "text", text: prompt }], timestamp: Date.now() }],
			}, { maxTokens: 8192, signal, cacheRetention: "none", sessionId: uuidv7() });

			if (signal.aborted || response.stopReason === "error" || response.stopReason === "aborted") return;
			const summary = response.content.filter((block) => block.type === "text")
				.map((block) => block.text).join("\n").trim();
			if (summary) {
				return { compaction: { summary, firstKeptEntryId, tokensBefore, usage: response.usage, details } };
			}
		} catch {
			// Let Pi use its default compaction when financial summarization fails.
			return;
		}
	});

	pi.registerCommand("stock", {
		description: "设置主标的和可选的 as_of。用法：/stock <股票代码> [as_of]",
		handler: async (args, ctx) => {
			try {
				const { symbol, asOf } = parseStockArgs(args);
				state.primarySymbol = symbol;
				if (!state.trackedSymbols.includes(symbol)) state.trackedSymbols.push(symbol);
				if (asOf !== undefined) state.asOf = asOf;
				persistState();
				ctx.ui.notify(`主标的已设为 ${symbol}。${cutoffNote()}`, "info");
			} catch (error) {
				ctx.ui.notify(error instanceof Error ? error.message : String(error), "error");
			}
		},
	});

	pi.registerCommand("asof", {
		description: "查看、锁定或解除 as_of。用法：/asof [日期、ISO 时间戳或 unlock]",
		handler: async (args, ctx) => {
			try {
				const command = parseAsOfArgs(args);
				if (command.action === "lock") {
					state.asOf = command.asOf;
					state.strictAsOf = true;
					persistState();
				} else if (command.action === "unlock") {
					const clearedOnlyAnchor = Boolean(state.asOf && !state.primarySymbol);
					state.asOf = undefined;
					state.strictAsOf = false;
					persistState();
					// Supersede the old cutoff note even when no anchor remains for before_agent_start.
					if (clearedOnlyAnchor) {
						pi.sendMessage(stateMessage());
						lastInjectedSignature = stateSignature(state);
					}
				}
				ctx.ui.notify(cutoffNote(), "info");
			} catch (error) {
				ctx.ui.notify(error instanceof Error ? error.message : String(error), "error");
			}
		},
	});

	pi.registerCommand("evidence", {
		description: "查看当前研究状态和取数记录。",
		handler: async (_args, ctx) => {
			ctx.ui.notify(formatEvidenceSummary(state), "info");
		},
	});

	pi.registerCommand("export-report", {
		description: "将最近一条助手回复导出为 Markdown。用法：/export-report [路径]",
		handler: async (args, ctx) => {
			try {
				const markdown = extractLastAssistantMarkdown(ctx.sessionManager.getBranch());
				if (!markdown) {
					ctx.ui.notify("当前分支没有可导出的助手回复。", "warning");
					return;
				}
				const requestedPath = parseExportReportArgs(args);
				const filenameAsOf = (state.asOf ?? "no-as-of").replace(/[^\w.+-]/g, "-");
				const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
				const filename = `${state.primarySymbol ?? "stock"}_${filenameAsOf}_${timestamp}.md`;
				const path = resolve(ctx.cwd, requestedPath ?? join("logs", "chat_reports", filename));
				await mkdir(dirname(path), { recursive: true });
				await writeFile(path, markdown, "utf8");
				ctx.ui.notify(`报告已保存至 ${path}`, "info");
			} catch (error) {
				ctx.ui.notify(error instanceof Error ? error.message : String(error), "error");
			}
		},
	});
}
