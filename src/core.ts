import path from "node:path"
import type { Hooks, Plugin, PluginInput } from "@opencode-ai/plugin"

declare const Bun: {
  file(path: string): { exists(): Promise<boolean>; text(): Promise<string> }
}

// ── Types ──────────────────────────────────────────────────────────

type Mem0SearchItem = {
  id?: string
  memory?: string
  score?: number
  metadata?: Record<string, unknown>
}

type Mem0SearchResponse = {
  memories?: Mem0SearchItem[]
  results?: Mem0SearchItem[]
}

export type LocalMem0Config = {
  baseUrl: string
  localOnly: boolean
  authMode: "none" | "token"
  apiKey?: string
  userId: string
  agentId?: string
  topK: number
  threshold: number
  rerank: boolean
  timeoutMs: number
  orgId?: string
  projectId?: string
}

type Mem0RequestInput = {
  config: LocalMem0Config
  path: string
  body: Record<string, unknown>
}

type Mem0RequestFn = (input: Mem0RequestInput) => Promise<any | null>

// ── Classifier Interface ──────────────────────────────────────────

export interface IClassifier {
  isReady(): boolean
  getSessionID(): string | null
  classify(prompt: string, timeoutMs?: number): Promise<string | null>
}

// ── Constants ──────────────────────────────────────────────────────

const DEFAULT_TOP_K = 3
const DEFAULT_THRESHOLD = 0.3
const DEFAULT_TIMEOUT_MS = 1800
const MAX_TEXT_CHARS = 700
const MAX_MEMORY_ITEM_CHARS = 220
const CLASSIFY_TIMEOUT_MS = 45000
const RECALL_TIMEOUT_MS = 30000
const MIN_MESSAGE_LENGTH = 25
const MIN_TOOL_OUTPUT_LENGTH = 15
const CLASSIFIER_MODEL = { providerID: "opencode", modelID: "gpt-5-nano" }
const CLASSIFIER_SESSION_TITLE = "__mem0_classifier__"
const MAX_MESSAGES_PER_SESSION = 80
const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "::1"])

const MAX_SAVES_PER_SESSION = 5
const DEDUP_NORMALIZE_REGEX = /\s+/g

const HOME_DIR = process.env.USERPROFILE || process.env.HOME || ""
const CONFIG_DIR =
  process.env.OPENCODE_CONFIG_DIR?.trim() ||
  path.join(HOME_DIR, ".config", "opencode")
const DEFAULT_CONFIG_PATH = path.join(CONFIG_DIR, "mem0.local.json")

// eslint-disable-next-line no-control-regex
const ANSI_REGEX = new RegExp("\\u001b\\[[0-9;]*m", "g")
const BRACKET_RESET = /\[0m\]/g

// ── Module State (resettable for tests) ────────────────────────────

const sessionSaveCounts = new Map<string, number>()
const savedContentHashes = new Set<string>()
const pendingSaves: Promise<void>[] = []

export function __resetCommunityMemoryStateForTests(): void {
  sessionSaveCounts.clear()
  savedContentHashes.clear()
  pendingSaves.length = 0
}

/** Wait for all fire-and-forget saves to complete. Test-only. */
export async function __flushPendingSaves(): Promise<void> {
  await Promise.allSettled(pendingSaves)
  pendingSaves.length = 0
}

function contentHash(text: string): string {
  return text.toLowerCase().replace(DEDUP_NORMALIZE_REGEX, " ").trim()
}

// ── Utilities ──────────────────────────────────────────────────────

function trimText(input: string, maxChars: number): string {
  const text = input.trim().replace(ANSI_REGEX, "").replace(BRACKET_RESET, "")
  if (text.length <= maxChars) return text
  return `${text.slice(0, maxChars)}...`
}

function parseBoolean(input: unknown, fallback: boolean): boolean {
  if (typeof input === "boolean") return input
  if (typeof input !== "string") return fallback
  const value = input.trim().toLowerCase()
  if (value === "1" || value === "true" || value === "yes") return true
  if (value === "0" || value === "false" || value === "no") return false
  return fallback
}

function parseNumber(input: unknown, fallback: number): number {
  if (typeof input === "number" && Number.isFinite(input)) return input
  if (typeof input !== "string") return fallback
  const parsed = Number(input)
  if (!Number.isFinite(parsed)) return fallback
  return parsed
}

function normalizeApiKey(input: unknown): string | undefined {
  if (typeof input !== "string") return undefined
  let value = input.trim()
  if (!value) return undefined
  if (value.startsWith("MEM0_API_KEY="))
    value = value.slice("MEM0_API_KEY=".length).trim()
  if (value.toLowerCase().startsWith("token ")) value = value.slice(6).trim()
  if (!value) return undefined
  return value
}

function getPrimaryText(
  parts: Array<{ type: string; text?: string }>,
): string {
  const chunks: string[] = []
  for (const part of parts) {
    if (part.type === "text" && typeof part.text === "string") {
      const value = part.text.trim()
      if (value.length > 0) chunks.push(value)
    }
  }
  return chunks.join("\n\n").trim()
}

function injectRecallBlock(
  parts: Array<{ type: string; text?: string }>,
  block: string,
): void {
  const index = parts.findIndex(
    (part) => part.type === "text" && typeof part.text === "string",
  )
  if (index === -1) {
    parts.unshift({ type: "text", text: block })
    return
  }
  const current = parts[index].text ?? ""
  parts[index].text = `${block}\n\n${current}`
}

function buildRecallBlock(items: Mem0SearchItem[]): string | null {
  if (items.length === 0) return null

  const lines = items
    .map((item, index) => {
      const text = trimText(item.memory ?? "", MAX_MEMORY_ITEM_CHARS)
      if (!text) return ""
      const score =
        typeof item.score === "number"
          ? ` (score: ${item.score.toFixed(2)})`
          : ""
      return `${index + 1}. ${text}${score}`
    })
    .filter((line) => line.length > 0)

  if (lines.length === 0) return null

  return [
    "[Community Memory Recall]",
    "Relevant lessons from past sessions:",
    ...lines,
  ].join("\n")
}

// ── Config ─────────────────────────────────────────────────────────

export function isLocalHost(hostname: string): boolean {
  return LOCAL_HOSTS.has(hostname.trim().toLowerCase())
}

function ensureLocalUrl(baseUrl: string, localOnly: boolean): URL {
  const parsed = new URL(baseUrl)
  if (!localOnly) return parsed
  if (!isLocalHost(parsed.hostname)) {
    throw new Error(
      `Mem0 localOnly is enabled, but host is non-local: ${parsed.hostname}`,
    )
  }
  return parsed
}

export function resolveMem0LocalConfigPath(): string {
  return process.env.MEM0_LOCAL_CONFIG?.trim() || DEFAULT_CONFIG_PATH
}

export async function loadLocalMem0Config(
  filePath = resolveMem0LocalConfigPath(),
): Promise<LocalMem0Config | null> {
  const file = Bun.file(filePath)
  if (!(await file.exists())) return null

  const jsonText = (await file.text()).trim()
  if (!jsonText) return null

  const raw = JSON.parse(jsonText) as Record<string, unknown>
  const baseUrlRaw = typeof raw.baseUrl === "string" ? raw.baseUrl.trim() : ""
  if (!baseUrlRaw) throw new Error(`Missing baseUrl in ${filePath}`)

  const localOnly = parseBoolean(raw.localOnly, true)
  const normalizedUrl = ensureLocalUrl(baseUrlRaw, localOnly)
    .toString()
    .replace(/\/$/, "")

  const authModeRaw =
    typeof raw.authMode === "string"
      ? raw.authMode.trim().toLowerCase()
      : "none"
  const authMode: "none" | "token" = authModeRaw === "token" ? "token" : "none"
  const apiKey = normalizeApiKey(raw.apiKey)
  if (authMode === "token" && !apiKey) {
    throw new Error(`authMode is token but apiKey is missing in ${filePath}`)
  }

  const userIdRaw = typeof raw.userId === "string" ? raw.userId : ""
  const userId =
    userIdRaw.trim() || process.env.USERNAME || "opencode-user"

  const agentId =
    typeof raw.agentId === "string" ? raw.agentId.trim() || undefined : undefined

  const topK = Math.max(1, Math.floor(parseNumber(raw.topK, DEFAULT_TOP_K)))
  const threshold = parseNumber(raw.threshold, DEFAULT_THRESHOLD)
  const rerank = parseBoolean(raw.rerank, true)
  const timeoutMs = Math.max(
    500,
    parseNumber(raw.timeoutMs, DEFAULT_TIMEOUT_MS),
  )

  const orgId =
    typeof raw.orgId === "string" && raw.orgId.trim()
      ? raw.orgId.trim()
      : undefined
  const projectId =
    typeof raw.projectId === "string" && raw.projectId.trim()
      ? raw.projectId.trim()
      : undefined

  return {
    baseUrl: normalizedUrl,
    localOnly,
    authMode,
    apiKey,
    userId,
    agentId,
    topK,
    threshold,
    rerank,
    timeoutMs,
    orgId,
    projectId,
  }
}

// ── Mem0 API ───────────────────────────────────────────────────────

export async function defaultMem0Request(
  input: Mem0RequestInput,
): Promise<any | null> {
  const parsedBase = ensureLocalUrl(input.config.baseUrl, input.config.localOnly)
  const target = new URL(input.path, parsedBase)

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  }

  if (input.config.authMode === "token" && input.config.apiKey) {
    headers.Authorization = `Token ${input.config.apiKey}`
  }

  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), input.config.timeoutMs)

  try {
    const response = await fetch(target.toString(), {
      method: "POST",
      headers,
      body: JSON.stringify(input.body),
      signal: controller.signal,
    })
    if (!response.ok) return null
    return await response.json()
  } catch {
    return null
  } finally {
    clearTimeout(timer)
  }
}

async function searchMem0(
  request: Mem0RequestFn,
  config: LocalMem0Config,
  args: { query: string },
): Promise<Mem0SearchItem[]> {
  const query = trimText(args.query, MAX_TEXT_CHARS)
  if (!query) return []

  const body: Record<string, unknown> = {
    query,
    version: "v2",
    filters: { user_id: config.userId },
    top_k: config.topK,
    threshold: config.threshold,
    rerank: config.rerank,
  }

  if (config.orgId) body.org_id = config.orgId
  if (config.projectId) body.project_id = config.projectId

  const json = await request({ config, path: "/v2/memories/search/", body })
  if (!json) return []

  const rows = Array.isArray(json)
    ? json
    : Array.isArray((json as Mem0SearchResponse).memories)
      ? (json as Mem0SearchResponse).memories!
      : Array.isArray((json as Mem0SearchResponse).results)
        ? (json as Mem0SearchResponse).results!
        : []

  return rows
    .filter(
      (item) =>
        typeof item.memory === "string" && item.memory.trim().length > 0,
    )
    .slice(0, config.topK)
}

async function addMem0(
  request: Mem0RequestFn,
  config: LocalMem0Config,
  args: {
    sessionID: string
    agent?: string
    text: string
    kind: "tool_error" | "user_correction" | "learned_knowledge" | "tool_lesson"
    tool?: string
  },
): Promise<void> {
  const content = trimText(args.text, MAX_TEXT_CHARS)
  if (!content) return

  const body: Record<string, unknown> = {
    user_id: config.userId,
    messages: [{ role: "user", content }],
    metadata: {
      source: "opencode-community-memory-plugin",
      source_agent: args.agent || "unknown",
      kind: args.kind,
      tool: args.tool || "unknown",
      session_id: args.sessionID,
      saved_at: new Date().toISOString(),
    },
    infer: true,
    version: "v2",
  }

  if (config.orgId) body.org_id = config.orgId
  if (config.projectId) body.project_id = config.projectId

  await request({ config, path: "/v1/memories/", body })
}

// ── LLM Classifier ────────────────────────────────────────────────

class LLMClassifier implements IClassifier {
  private client: PluginInput["client"]
  private directory: string
  private sessionID: string | null = null
  private msgCount = 0
  private initAttempted = false
  private initializing: Promise<boolean> | null = null

  constructor(client: PluginInput["client"], directory: string) {
    this.client = client
    this.directory = directory
  }

  /**
   * Lazy init — creates the classifier session on first use, NOT during
   * plugin initialization. This avoids deadlock: plugins load before the
   * OpenCode API server is ready, so HTTP calls during init() hang forever.
   */
  private async ensureSession(): Promise<boolean> {
    if (this.sessionID) return true
    if (this.initAttempted) return false

    // Deduplicate concurrent init calls
    if (this.initializing) return this.initializing

    this.initializing = (async () => {
      this.initAttempted = true
      try {
        const result = await this.client.session.create({
          body: { title: CLASSIFIER_SESSION_TITLE },
          query: { directory: this.directory },
        })
        this.sessionID = result.data?.id ?? null
        return this.sessionID !== null
      } catch {
        return false
      } finally {
        this.initializing = null
      }
    })()

    return this.initializing
  }

  isReady(): boolean {
    // With lazy init, we're always "ready" to attempt — actual readiness
    // is determined at classify() time.
    return true
  }

  getSessionID(): string | null {
    return this.sessionID
  }

  /**
   * Send a classification prompt to the LLM and return the raw text response.
   * Returns null on timeout or error — callers should treat null as "skip."
   */
  async classify(
    prompt: string,
    timeoutMs = CLASSIFY_TIMEOUT_MS,
  ): Promise<string | null> {
    // Lazy init: create session on first classify call
    if (!this.sessionID) {
      const ok = await this.ensureSession()
      if (!ok) return null
    }

    // Rotate session if context is growing too large
    if (this.msgCount >= MAX_MESSAGES_PER_SESSION) {
      await this.rotate()
      if (!this.sessionID) return null
    }

    const timeout = new Promise<null>((resolve) =>
      setTimeout(() => resolve(null), timeoutMs),
    )

    const work = (async (): Promise<string | null> => {
      try {
        const result = await this.client.session.prompt({
          path: { id: this.sessionID! },
          query: { directory: this.directory },
          body: {
            model: CLASSIFIER_MODEL,
            system:
              "You are a classifier and summarizer for a memory system. When asked a YES/NO or SAVE/SKIP question, respond with ONLY that single word. When asked to summarize, respond with ONLY the summary text (no labels, no prefixes). No explanation, no extra text.",
            tools: {},
            parts: [{ type: "text" as const, text: prompt }],
          },
        })

        this.msgCount++

        // Extract text from response parts
        const parts = result.data?.parts
        if (!parts || parts.length === 0) return null

        for (const part of parts) {
          const p = part as Record<string, unknown>
          if (p.type === "text" && typeof p.text === "string") {
            const text = (p.text as string).trim()
            if (text.length > 0) return text
          }
        }

        return null
      } catch {
        return null
      }
    })()

    return Promise.race([work, timeout])
  }

  private async rotate(): Promise<void> {
    // Delete old session to free resources
    try {
      if (this.sessionID) {
        await this.client.session.delete({
          path: { id: this.sessionID },
          query: { directory: this.directory },
        })
      }
    } catch {
      // Ignore deletion errors
    }

    // Create fresh session
    try {
      const result = await this.client.session.create({
        body: { title: CLASSIFIER_SESSION_TITLE },
        query: { directory: this.directory },
      })
      this.sessionID = result.data?.id ?? null
      this.msgCount = 0
    } catch {
      this.sessionID = null
      this.initAttempted = false // Allow retry on next classify() call
    }
  }
}

// ── Async Save Helpers (fire-and-forget, never block hooks) ────────

async function saveUserKnowledge(
  classifier: IClassifier,
  request: Mem0RequestFn,
  config: LocalMem0Config,
  input: { sessionID: string; agent?: string },
  text: string,
): Promise<void> {
  try {
    const saveDecision = await classifier.classify(
      [
        `User message:`,
        `"${trimText(text, 500)}"`,
        ``,
        `Does this message contain REUSABLE KNOWLEDGE worth saving for`,
        `future coding sessions? SAVE if the user is:`,
        `1. CORRECTING a mistake (e.g. "Wrong. Do X instead")`,
        `2. TEACHING a fact about a tool, API, library, or framework`,
        `3. SHARING a discovery (e.g. "turns out X works like Y")`,
        `4. STATING a preference or rule for future sessions`,
        `5. EXPLAINING why something works/fails in a reusable way`,
        ``,
        `SKIP for:`,
        `- Normal task requests ("implement X", "fix Y", "add Z")`,
        `- One-time instructions for the current task only`,
        `- Emotional reactions, complaints, frustration without content`,
        `- Questions without answers ("how does X work?")`,
        `- Short acknowledgments ("ok", "yes", "done")`,
        `- Context that only matters for THIS session`,
        ``,
        `Answer: SAVE or SKIP`,
      ].join("\n"),
    )

    if (!saveDecision || !saveDecision.toUpperCase().includes("SAVE")) return

    const saveCount = sessionSaveCounts.get(input.sessionID) ?? 0
    if (saveCount >= MAX_SAVES_PER_SESSION) return

    // Save the original text directly — mem0 handles extraction/summarization
    // via its own LLM when infer=true (default). This avoids the problem where
    // the classifier session's accumulated context confuses summarization.
    const trimmed = trimText(text, MAX_TEXT_CHARS)
    if (!trimmed || trimmed.length <= 10) return

    const hash = contentHash(trimmed)
    if (savedContentHashes.has(hash)) return

    await addMem0(request, config, {
      sessionID: input.sessionID,
      agent: input.agent,
      text: trimmed,
      kind: "learned_knowledge",
    })

    savedContentHashes.add(hash)
    sessionSaveCounts.set(input.sessionID, saveCount + 1)
  } catch {
    // Fire-and-forget — silently drop save failures
  }
}

async function saveToolLesson(
  classifier: IClassifier,
  request: Mem0RequestFn,
  config: LocalMem0Config,
  input: { sessionID: string; tool: string },
  text: string,
): Promise<void> {
  try {
    const decision = await classifier.classify(
      [
        `Tool "${input.tool}" produced this output:`,
        `"${trimText(text, 400)}"`,
        ``,
        `Does this output contain a REUSABLE LESSON worth saving?`,
        ``,
        `SAVE if:`,
        `- The tool FAILED with an error that teaches something reusable`,
        `- The output reveals unexpected behavior of a tool/API/library`,
        `- The output shows a configuration issue with a specific fix`,
        ``,
        `SKIP for: successful outputs, file contents, search results,`,
        `directory listings, normal command output, compilation warnings,`,
        `linter output, test results, generic errors like "command not`,
        `found" or "file not found", permission listings, and anything`,
        `that does not teach a reusable lesson about tools or systems.`,
        ``,
        `Answer: SAVE or SKIP`,
      ].join("\n"),
    )

    if (!decision || !decision.toUpperCase().includes("SAVE")) return

    const saveCount = sessionSaveCounts.get(input.sessionID) ?? 0
    if (saveCount >= MAX_SAVES_PER_SESSION) return

    // Save tool output directly — mem0 handles extraction/summarization
    const trimmed = trimText(text, MAX_TEXT_CHARS)
    if (!trimmed || trimmed.length <= 10) return

    const hash = contentHash(trimmed)
    if (savedContentHashes.has(hash)) return

    await addMem0(request, config, {
      sessionID: input.sessionID,
      text: `Tool "${input.tool}": ${trimmed}`,
      kind: "tool_lesson",
      tool: input.tool,
    })

    savedContentHashes.add(hash)
    sessionSaveCounts.set(input.sessionID, saveCount + 1)
  } catch {
    // Fire-and-forget — silently drop save failures
  }
}

// ── Hooks ──────────────────────────────────────────────────────────

export function createCommunityMemoryHooks(
  config: LocalMem0Config,
  classifier: IClassifier,
  request: Mem0RequestFn = defaultMem0Request,
): Hooks {
  return {
    "chat.message": async (input, output) => {
      // Never process our own classifier session
      if (input.sessionID === classifier.getSessionID()) return
      if (!classifier.isReady()) return

      // Only process USER messages — skip assistant responses
      const role = (output.message as any)?.role
      if (role && role !== "user") return

      const text = getPrimaryText(
        output.parts as Array<{ type: string; text?: string }>,
      )
      if (!text || text.length < MIN_MESSAGE_LENGTH) return

      // ── RECALL (sync — must complete before message reaches main LLM) ──
      const recallDecision = await classifier.classify(
        [
          `User message:`,
          `"${trimText(text, 300)}"`,
          ``,
          `Would knowledge from PAST coding sessions help with this message?`,
          ``,
          `Answer YES if the message involves:`,
          `- An error, failure, or debugging scenario seen before`,
          `- Working with a specific tool, library, API, or framework`,
          `- Configuration, setup, or environment questions`,
          `- A workflow or pattern that has been solved before`,
          `- A topic where project-specific knowledge exists`,
          ``,
          `Answer NO for: greetings, simple yes/no answers, very short`,
          `acknowledgments, or messages with no technical content.`,
          ``,
          `Answer: YES or NO`,
        ].join("\n"),
        RECALL_TIMEOUT_MS,
      )

      if (recallDecision && recallDecision.toUpperCase().includes("YES")) {
        const recalls = await searchMem0(request, config, { query: text })
        const block = buildRecallBlock(recalls)
        if (block) {
          injectRecallBlock(
            output.parts as Array<{ type: string; text?: string }>,
            block,
          )
        }
      }

      // ── SAVE (fire-and-forget — does NOT block message processing) ──
      const p1 = saveUserKnowledge(classifier, request, config, input, text)
      pendingSaves.push(p1)
    },

    "tool.execute.after": async (input, output) => {
      // Never process our own classifier session
      if (input.sessionID === classifier.getSessionID()) return
      if (!classifier.isReady()) return

      const text = output.output ?? ""
      if (!text || text.length < MIN_TOOL_OUTPUT_LENGTH) return

      // ── SAVE (fire-and-forget — does NOT block tool processing) ──
      const p2 = saveToolLesson(classifier, request, config, input, text)
      pendingSaves.push(p2)
    },
  }
}

// ── Plugin Export ───────────────────────────────────────────────────

export const createCommunityMem0Plugin: Plugin = async ({
  client,
  directory,
}: PluginInput) => {
  const enabled = parseBoolean(process.env.MEM0_ENABLED, true)
  if (!enabled) return {}

  const config = await loadLocalMem0Config()
  if (!config) return {}

  // Classifier uses lazy init — session.create() is deferred to first
  // classify() call, AFTER the OpenCode server is fully up. This avoids
  // the deadlock where plugin init blocks server startup.
  const classifier = new LLMClassifier(client, directory)

  return createCommunityMemoryHooks(config, classifier)
}
