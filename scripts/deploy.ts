/**
 * Deploy: копирует src/ в ~/.config/opencode/ чтобы OpenCode загрузил плагин.
 * Запуск: bun run deploy
 */
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import path from "node:path"
import os from "node:os"

const home = os.homedir()
const configDir = path.join(home, ".config", "opencode")
const pluginsDir = path.join(configDir, "plugins")
const mem0Dir = path.join(configDir, "mem0")

mkdirSync(pluginsDir, { recursive: true })
mkdirSync(mem0Dir, { recursive: true })

const srcDir = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Z]:)/i, "$1")), "..", "src")

// plugin.ts: при деплое меняем import path с "./core" на "../mem0/community-mem0-core"
const pluginSrc = readFileSync(path.join(srcDir, "plugin.ts"), "utf-8")
const pluginDeployed = pluginSrc.replace(
  /from\s+["']\.\/core["']/g,
  'from "../mem0/community-mem0-core"',
)
writeFileSync(path.join(pluginsDir, "community-mem0-memory.ts"), pluginDeployed)

copyFileSync(
  path.join(srcDir, "core.ts"),
  path.join(mem0Dir, "community-mem0-core.ts"),
)

console.log("Deployed:")
console.log(`  ${path.join(pluginsDir, "community-mem0-memory.ts")}`)
console.log(`  ${path.join(mem0Dir, "community-mem0-core.ts")}`)
console.log("\nПерезапусти OpenCode чтобы изменения вступили в силу.")
