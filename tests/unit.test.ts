import { afterEach, beforeEach, describe, expect, it } from "bun:test"
import os from "node:os"
import path from "node:path"
import { mkdtemp, rm, writeFile } from "node:fs/promises"

import {
  __resetCommunityMemoryStateForTests,
  __flushPendingSaves,
  createCommunityMem0Plugin,
  createCommunityMemoryHooks,
  defaultMem0Request,
  isLocalHost,
  loadLocalMem0Config,
  type IClassifier,
  type LocalMem0Config,
} from "../src/core"

// ── Mock Classifier ─────────────────────────────────────────────────
// Deterministic classifier for tests: always recalls, always saves,
// and extracts quoted text for summarization.

class AlwaysClassifier implements IClassifier {
  isReady(): boolean {
    return true
  }

  getSessionID(): string | null {
    return "__test_classifier__"
  }

  async classify(prompt: string): Promise<string> {
    if (prompt.includes("YES or NO")) return "YES"
    if (prompt.includes("SAVE or SKIP")) return "SAVE"
    // Summarization: extract the last quoted text from the prompt
    const matches = prompt.match(/"([^"]+)"/g)
    if (matches && matches.length > 0) {
      const last = matches[matches.length - 1]
      return last.slice(1, -1) // remove surrounding quotes
    }
    return "summary"
  }
}

// ── Mock Types ──────────────────────────────────────────────────────

type StoredMemory = {
  memory: string
  metadata: Record<string, unknown>
}

function createMockServer() {
  const searchRequests: Array<Record<string, unknown>> = []
  const addRequests: Array<Record<string, unknown>> = []
  const store: StoredMemory[] = []

  const server = Bun.serve({
    port: 0,
    fetch: async (request: Request) => {
      const url = new URL(request.url)

      if (request.method === "POST" && url.pathname === "/v2/memories/search/") {
        const body = (await request.json()) as Record<string, unknown>
        searchRequests.push(body)
        return Response.json({
          memories: store.map((entry, index) => ({
            id: `mem_${index + 1}`,
            memory: entry.memory,
            score: 0.60,
            metadata: entry.metadata,
          })),
        })
      }

      if (request.method === "POST" && url.pathname === "/v1/memories/") {
        const body = (await request.json()) as Record<string, any>
        addRequests.push(body)
        const memory = String(body?.messages?.[0]?.content ?? "")
        const metadata = (body?.metadata as Record<string, unknown>) ?? {}
        store.push({ memory, metadata })
        return Response.json([
          {
            id: `mem_${store.length}`,
            event: "ADD",
            data: { memory },
          },
        ])
      }

      return new Response("not-found", { status: 404 })
    },
  })

  return {
    server,
    baseUrl: `http://127.0.0.1:${server.port}`,
    searchRequests,
    addRequests,
    store,
  }
}

function createConfig(baseUrl: string): LocalMem0Config {
  return {
    baseUrl,
    localOnly: true,
    authMode: "none",
    userId: "zap-test",
    topK: 3,
    threshold: 0.3,
    rerank: true,
    timeoutMs: 2000,
  }
}

describe("community-mem0-memory local-only", () => {
  beforeEach(() => {
    __resetCommunityMemoryStateForTests()
  })

  it("accepts local hosts and rejects non-local hosts", async () => {
    expect(isLocalHost("127.0.0.1")).toBe(true)
    expect(isLocalHost("localhost")).toBe(true)
    expect(isLocalHost("::1")).toBe(true)
    expect(isLocalHost("not-local.invalid")).toBe(false)

    const dir = await mkdtemp(path.join(os.tmpdir(), "mem0-local-config-"))
    const filePath = path.join(dir, "mem0.local.json")

    await writeFile(
      filePath,
      JSON.stringify({
        baseUrl: "https://not-local.invalid",
        localOnly: true,
        authMode: "none",
        userId: "x",
      })
    )

    await expect(loadLocalMem0Config(filePath)).rejects.toThrow("non-local")
    await rm(dir, { recursive: true, force: true })
  })

  it("loads valid local config from file", async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), "mem0-local-config-"))
    const filePath = path.join(dir, "mem0.local.json")

    await writeFile(
      filePath,
      JSON.stringify({
        baseUrl: "http://127.0.0.1:9000",
        localOnly: true,
        authMode: "none",
        userId: "zap-local",
        topK: 4,
      })
    )

    const config = await loadLocalMem0Config(filePath)
    expect(config).not.toBeNull()
    expect(config?.baseUrl).toBe("http://127.0.0.1:9000")
    expect(config?.topK).toBe(4)
    expect(config?.userId).toBe("zap-local")

    await rm(dir, { recursive: true, force: true })
  })

  it("requires apiKey when authMode is token", async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), "mem0-local-config-"))
    const filePath = path.join(dir, "mem0.local.json")

    await writeFile(
      filePath,
      JSON.stringify({
        baseUrl: "http://127.0.0.1:9000",
        localOnly: true,
        authMode: "token",
        userId: "zap-local",
      })
    )

    await expect(loadLocalMem0Config(filePath)).rejects.toThrow("apiKey is missing")
    await rm(dir, { recursive: true, force: true })
  })

  it("blocks request when config contains non-local host", async () => {
    await expect(
      defaultMem0Request({
        config: {
          baseUrl: "https://not-local.invalid",
          localOnly: true,
          authMode: "none",
          userId: "zap-test",
          topK: 3,
          threshold: 0.3,
          rerank: true,
          timeoutMs: 1000,
        },
        path: "/v2/memories/search/",
        body: { query: "hello", filters: { AND: [{ user_id: "zap-test" }] } },
      })
    ).rejects.toThrow("non-local")
  })
})

describe("community-mem0-memory integration", () => {
  let server: ReturnType<typeof createMockServer> | null = null

  beforeEach(() => {
    __resetCommunityMemoryStateForTests()
    server = createMockServer()
  })

  afterEach(() => {
    server?.server.stop(true)
    server = null
  })

  it("uses shared memory filters (no agent_id partition) and stores source_agent metadata", async () => {
    if (!server) throw new Error("mock server not initialized")

    const classifier = new AlwaysClassifier()
    const hooks = createCommunityMemoryHooks(createConfig(server.baseUrl), classifier)

    await hooks["tool.execute.after"]?.(
      {
        tool: "bash",
        sessionID: "session-a",
        callID: "call-1",
        args: {},
      },
      {
        title: "Command failed",
        output: "Error: invalid syntax",
        metadata: {},
      }
    )

    await hooks["chat.message"]?.(
      {
        sessionID: "session-a",
        agent: "oracle",
      },
      {
        message: { role: "user" } as any,
        parts: [{ type: "text", text: "Wrong. Use ConvertFrom-Json instead." }],
      }
    )

    await hooks["chat.message"]?.(
      {
        sessionID: "session-b",
        agent: "sisyphus",
      },
      {
        message: { role: "user" } as any,
        parts: [{ type: "text", text: "How should I parse JSON in PowerShell?" }],
      }
    )

    expect(server.searchRequests.length).toBeGreaterThanOrEqual(1)
    const searchBody = server.searchRequests.at(-1) as Record<string, unknown>
    expect(JSON.stringify(searchBody.filters)).not.toContain("agent_id")

    await __flushPendingSaves()
    expect(server.addRequests.length).toBeGreaterThanOrEqual(2)
    const correctionAdd = server.addRequests.find(
      (req: Record<string, any>) => req.metadata?.source_agent === "oracle"
    ) as Record<string, any> | undefined
    expect(correctionAdd).toBeDefined()
    expect(correctionAdd!.metadata.source_agent).toBe("oracle")
  })

  it("automatically searches on non-empty messages and injects recall only when memories exist", async () => {
    if (!server) throw new Error("mock server not initialized")

    const classifier = new AlwaysClassifier()
    const hooks = createCommunityMemoryHooks(createConfig(server.baseUrl), classifier)

    const firstOutput = {
      message: { role: "user" } as any,
      parts: [{ type: "text", text: "hello there, this is a test message" }],
    }

    await hooks["chat.message"]?.(
      {
        sessionID: "session-1",
        agent: "oracle",
      },
      firstOutput
    )

    // Search was performed (recall) but store was empty so no recall block
    expect(server.searchRequests.length).toBeGreaterThanOrEqual(1)
    expect(firstOutput.parts[0]?.text?.includes("[Community Memory Recall]")).toBe(false)

    server.store.push({
      memory: "For PowerShell JSON parsing, prefer ConvertFrom-Json.",
      metadata: {},
    })

    const output = {
      message: { role: "user" } as any,
      parts: [{ type: "text", text: "How do I fix this failed command?" }],
    }

    await hooks["chat.message"]?.(
      {
        sessionID: "session-2",
        agent: "sisyphus",
      },
      output
    )

    // Now store has items, so recall block should be injected
    expect(server.searchRequests.length).toBeGreaterThanOrEqual(2)
    expect(output.parts[0]?.text?.includes("[Community Memory Recall]")).toBe(true)
  })

  it("does not require specific trigger words for recall", async () => {
    if (!server) throw new Error("mock server not initialized")

    const classifier = new AlwaysClassifier()
    const hooks = createCommunityMemoryHooks(createConfig(server.baseUrl), classifier)
    server.store.push({
      memory: "Always apply changes in local install config.",
      metadata: {},
    })

    const output = {
      message: { role: "user" } as any,
      parts: [{ type: "text", text: "Apply this in my installation config only." }],
    }

    await hooks["chat.message"]?.(
      {
        sessionID: "no-keywords",
        agent: "sisyphus",
      },
      output
    )

    expect(server.searchRequests.length).toBeGreaterThanOrEqual(1)
    expect(output.parts[0]?.text?.includes("[Community Memory Recall]")).toBe(true)
  })

  it("captures correction after tool failure and recalls it in a new session", async () => {
    if (!server) throw new Error("mock server not initialized")

    const classifier = new AlwaysClassifier()
    const hooks = createCommunityMemoryHooks(createConfig(server.baseUrl), classifier)

    await hooks["tool.execute.after"]?.(
      {
        tool: "bash",
        sessionID: "real-a",
        callID: "call-fail",
        args: {},
      },
      {
        title: "Command failed",
        output: "Error: edited wrong repository path",
        metadata: {},
      }
    )

    await hooks["chat.message"]?.(
      {
        sessionID: "real-a",
        agent: "oracle",
      },
      {
        message: { role: "user" } as any,
        parts: [{ type: "text", text: "Wrong. Apply changes only on local install config, not source repo." }],
      }
    )

    await __flushPendingSaves()

    const newSessionOutput = {
      message: { role: "user" } as any,
      parts: [{ type: "text", text: "How should I implement this on my machine?" }],
    }

    await hooks["chat.message"]?.(
      {
        sessionID: "real-b",
        agent: "sisyphus",
      },
      newSessionOutput
    )

    expect(newSessionOutput.parts[0]?.text?.includes("[Community Memory Recall]")).toBe(true)
    expect(newSessionOutput.parts[0]?.text?.includes("local install config")).toBe(true)
  })

  it("works across many practical examples from this session", async () => {
    if (!server) throw new Error("mock server not initialized")

    const classifier = new AlwaysClassifier()
    const hooks = createCommunityMemoryHooks(createConfig(server.baseUrl), classifier)
    const examples = [
      {
        failure: "Error: used cloud endpoint instead of local host",
        correction: "Wrong. Local only, no cloud endpoints.",
        query: "How should memory endpoint be configured?",
        expectText: "Local only",
      },
      {
        failure: "Error: required manual env var every session",
        correction: "Wrong. Must work automatically from local config file.",
        query: "How should startup be configured?",
        expectText: "automatically",
      },
      {
        failure: "Error: memory partitioned by agent_id",
        correction: "Wrong. Memory must be shared globally across all agents.",
        query: "Should memory be split per agent?",
        expectText: "shared globally",
      },
      {
        failure: "Error: no real tests, only appearance",
        correction: "Wrong. Need automatic tests proving real behavior.",
        query: "How do we validate this solution?",
        expectText: "automatic tests",
      },
      {
        failure: "Error: touched source repo instead of install config",
        correction: "Wrong. Change only installation files under .config/opencode.",
        query: "Where should changes be applied?",
        expectText: ".config/opencode",
      },
    ]

    for (const item of examples) {
      server.store.length = 0
      server.searchRequests.length = 0
      server.addRequests.length = 0
      // Also reset module state per iteration to avoid cross-iteration dedup
      __resetCommunityMemoryStateForTests()

      await hooks["tool.execute.after"]?.(
        {
          tool: "bash",
          sessionID: `s-${item.expectText}`,
          callID: `c-${item.expectText}`,
          args: {},
        },
        {
          title: "Command failed",
          output: item.failure,
          metadata: {},
        }
      )

      await hooks["chat.message"]?.(
        {
          sessionID: `s-${item.expectText}`,
          agent: "oracle",
        },
        {
          message: { role: "user" } as any,
          parts: [{ type: "text", text: item.correction }],
        }
      )

      // Flush fire-and-forget saves before checking
      await __flushPendingSaves()

      const output = {
        message: { role: "user" } as any,
        parts: [{ type: "text", text: item.query }],
      }

      await hooks["chat.message"]?.(
        {
          sessionID: `new-${item.expectText}`,
          agent: "sisyphus",
        },
        output
      )

      if (server.searchRequests.length === 0) {
        throw new Error(`No search request for query: ${item.query}; store=${server.store.length}`)
      }

      if (!output.parts[0]?.text?.includes("[Community Memory Recall]")) {
        throw new Error(
          `Missing recall block for query: ${item.query}; store=${server.store.length}; searches=${server.searchRequests.length}; data=${JSON.stringify(server.store)}`
        )
      }
      expect(output.parts[0]?.text?.includes("[Community Memory Recall]")).toBe(true)
      expect(output.parts[0]?.text?.toLowerCase().includes(item.expectText.toLowerCase())).toBe(true)
    }
  })

  it("supports Russian correction capture and recall in a new session", async () => {
    if (!server) throw new Error("mock server not initialized")

    const classifier = new AlwaysClassifier()
    const hooks = createCommunityMemoryHooks(createConfig(server.baseUrl), classifier)

    await hooks["chat.message"]?.(
      {
        sessionID: "ru-a",
        agent: "oracle",
      },
      {
        message: { role: "user" } as any,
        parts: [{ type: "text", text: "Неправильно. Нужно менять только локальную установку в .config/opencode." }],
      }
    )

    await __flushPendingSaves()
    expect(server.addRequests.length).toBeGreaterThanOrEqual(1)
    const lastAdd = server.addRequests.at(-1) as Record<string, any>
    expect(lastAdd.metadata.kind).toBe("learned_knowledge")

    const output = {
      message: { role: "user" } as any,
      parts: [{ type: "text", text: "Как правильно вносить изменения?" }],
    }

    await hooks["chat.message"]?.(
      {
        sessionID: "ru-b",
        agent: "sisyphus",
      },
      output
    )

    expect(server.searchRequests.length).toBeGreaterThanOrEqual(1)
    expect(output.parts[0]?.text?.includes("[Community Memory Recall]")).toBe(true)
    expect(output.parts[0]?.text?.includes("локальную установку")).toBe(true)
  })

  it("deduplicates identical saves within the same process", async () => {
    if (!server) throw new Error("mock server not initialized")

    const classifier = new AlwaysClassifier()
    const hooks = createCommunityMemoryHooks(createConfig(server.baseUrl), classifier)

    const correctionText = "Wrong. Always use tabs instead of spaces."

    // First save — should succeed
    await hooks["chat.message"]?.(
      {
        sessionID: "dedup-a",
        agent: "oracle",
      },
      {
        message: { role: "user" } as any,
        parts: [{ type: "text", text: correctionText }],
      }
    )

    await __flushPendingSaves()
    const countAfterFirst = server.addRequests.length

    // Same correction again — should be deduped
    await hooks["chat.message"]?.(
      {
        sessionID: "dedup-b",
        agent: "oracle",
      },
      {
        message: { role: "user" } as any,
        parts: [{ type: "text", text: correctionText }],
      }
    )

    // addRequests should NOT have increased (dedup kicked in)
    await __flushPendingSaves()
    expect(server.addRequests.length).toBe(countAfterFirst)
  })

  it("respects per-session rate limit", async () => {
    if (!server) throw new Error("mock server not initialized")

    const classifier = new AlwaysClassifier()
    const hooks = createCommunityMemoryHooks(createConfig(server.baseUrl), classifier)

    // Fire MAX_SAVES_PER_SESSION + 2 corrections on the same session
    for (let i = 0; i < 7; i++) {
      await hooks["chat.message"]?.(
        {
          sessionID: "rate-limit-session",
          agent: "oracle",
        },
        {
          message: { role: "user" } as any,
          parts: [{ type: "text", text: `Wrong. Use method_${i} instead of old_method_${i}.` }],
        }
      )
    }

    // Should have at most 5 saves (MAX_SAVES_PER_SESSION)
    await __flushPendingSaves()
    expect(server.addRequests.length).toBeLessThanOrEqual(5)
    expect(server.addRequests.length).toBeGreaterThanOrEqual(1)
  })
})

describe("community-mem0-memory plugin bootstrap", () => {
  const originalConfigPath = process.env.MEM0_LOCAL_CONFIG
  const originalEnabled = process.env.MEM0_ENABLED

  beforeEach(() => {
    __resetCommunityMemoryStateForTests()
    process.env.MEM0_ENABLED = "true"
  })

  afterEach(async () => {
    if (originalConfigPath === undefined) delete process.env.MEM0_LOCAL_CONFIG
    else process.env.MEM0_LOCAL_CONFIG = originalConfigPath

    if (originalEnabled === undefined) delete process.env.MEM0_ENABLED
    else process.env.MEM0_ENABLED = originalEnabled
  })

  it("returns empty hooks when config file is missing", async () => {
    process.env.MEM0_LOCAL_CONFIG = path.join(os.tmpdir(), "missing-mem0-config.json")
    const hooks = await createCommunityMem0Plugin({} as any)
    expect(Object.keys(hooks)).toHaveLength(0)
  })

  it("returns hooks even without valid client (lazy init defers session creation)", async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), "mem0-plugin-config-"))
    const filePath = path.join(dir, "mem0.local.json")
    await writeFile(
      filePath,
      JSON.stringify({
        baseUrl: "http://127.0.0.1:9999",
        localOnly: true,
        authMode: "none",
        userId: "zap-local",
      })
    )

    delete process.env.MEM0_API_KEY
    process.env.MEM0_LOCAL_CONFIG = filePath

    // With lazy init, plugin always returns hooks — classifier session
    // is created on first classify() call, not during plugin bootstrap.
    // This prevents deadlock when plugins load before the API server.
    const hooks = await createCommunityMem0Plugin({} as any)
    expect(Object.keys(hooks).length).toBeGreaterThanOrEqual(2)
    expect(hooks["chat.message"]).toBeDefined()
    expect(hooks["tool.execute.after"]).toBeDefined()

    await rm(dir, { recursive: true, force: true })
  })
})
