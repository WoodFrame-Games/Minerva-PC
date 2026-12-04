// language: JavaScript (ESM), file: index.js, target: OpenCode V1 provider
// MINERVA GigaChat4 provider: starts minerva_serve.py (Vulkan llama-server,
// ngl=99 + ncmoe=30 tensor-role split, mmap, q8_0 KV, ctx 32768, job-object
// commit cap 22.5GB) on demand and exposes it to OpenCode.
// Measured: 13.2 t/s at ctx 4096 (was 9.5 with the -ngl 9 layer split),
// VRAM 3.5GB instead of 5.3GB, commit 4568MB instead of 6799MB.
import { spawn } from "node:child_process";
import fs from "node:fs";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";

const PORT = 8082;
const BASE = `http://127.0.0.1:${PORT}/v1`;
const HEALTH = `http://127.0.0.1:${PORT}/health`;
const DIR = "C:/Work/gigachat-native-provider";
const SERVE = `${DIR}/minerva_serve.py`;
const LOG = `${DIR}/native.log`;

function log(message) {
  try {
    fs.appendFileSync(LOG, `${new Date().toISOString()} ${message}\n`);
  } catch {}
}

let starting = null;
let healthyUntil = 0;
let mode = process.env.MINERVA_MODE || "interactive";

async function isHealthy() {
  if (Date.now() < healthyUntil) return true;
  try {
    const r = await fetch(HEALTH, { signal: AbortSignal.timeout(1500) });
    if (r.ok) {
      healthyUntil = Date.now() + 2000;
      return true;
    }
  } catch {}
  return false;
}

async function ensureService() {
  if (await isHealthy()) return true;
  if (!starting) {
    starting = (async () => {
      log(`minerva serve down, starting gigachat4 (GPU, mode ${mode})`);
      const child = spawn("python", [SERVE], {
        env: { ...process.env, MINERVA_MODE: mode },
        detached: true,
        stdio: "ignore",
        windowsHide: true,
      });
      child.unref();

      // The 22GB GGUF loads through mmap + a tensor-role split (all layers
      // on the GPU, experts of the first 30 layers host-side); allow a
      // generous window on cold cache.
      const deadline = Date.now() + 600_000;
      while (Date.now() < deadline) {
        if (await isHealthy()) {
          log(`minerva serve healthy (pid ${child.pid})`);
          return true;
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
      log("minerva serve did not become healthy within 600s");
      return false;
    })().finally(() => {
      starting = null;
    });
  }
  return starting;
}

async function managedFetch(input, init = {}) {
  await ensureService();

  // GigaChat4 spends the whole output budget on reasoning before reaching
  // `content`; thinking stays off for responsive OpenCode turns, tool calls
  // keep working either way.
  let request = { ...init };
  try {
    const body = JSON.parse(init.body);
    body.chat_template_kwargs = {
      ...(body.chat_template_kwargs || {}),
      enable_thinking: false,
    };
    request = { ...init, body: JSON.stringify(body) };
  } catch {}
  try {
    fs.appendFileSync(
      LOG,
      `${new Date().toISOString()} REQUEST ${String(init.body || "").slice(0, 2500)}\n`,
    );
  } catch {}

  try {
    return await fetch(input, request);
  } catch (err) {
    const code = err?.cause?.code || err?.code;
    if (code === "ECONNREFUSED" || code === "ECONNRESET" || code === "UND_ERR_SOCKET") {
      log(`connection lost (${code}), restarting minerva serve`);
      healthyUntil = 0;
      await ensureService();
      return fetch(input, request);
    }
    throw err;
  }
}

ensureService().catch((err) => log("startup failed: " + err.message));

function sdkFor(settings = {}) {
  // `mode` comes out of the destructuring as a const binding, so it must
  // not be assigned to: the module-level `mode` is what the spawn uses.
  const { baseURL, mode: requestedMode, ...rest } = settings;
  // The serve script reads MINERVA_MODE: interactive (32k), session
  // (128k) or archive (the native 1M context at q4_0). The mode is
  // picked up by the server that gets (re)spawned from here.
  // the mode is a server-level setting: it is written only when the
  // caller asks for one, and a change stops the running server so the
  // next request respawns it in the new mode
  if (requestedMode) {
    const effective = String(requestedMode);
    try {
      fs.writeFileSync(`${DIR}/mode.txt`, effective);
      try {
        const pid = fs.readFileSync(`${DIR}/server.pid`, "utf8").trim();
        if (pid && /^\d+$/.test(pid)) {
          spawn("taskkill", ["/F", "/PID", pid], { windowsHide: true });
          log(`stopped server pid ${pid} for a mode change`);
        }
      } catch {}
    } catch {}
    process.env.MINERVA_MODE = effective;
    mode = effective;
    log(`serve mode set to ${mode}`);
  }
  return createOpenAICompatible({
    ...rest,
    baseURL: baseURL || BASE,
    apiKey: "local",
    name: "gigachat-native",
    fetch: managedFetch,
  });
}

export function model(modelID, settings) {
  return sdkFor(settings).languageModel(modelID);
}

export function createProvider(options = {}) {
  const sdk = sdkFor(options);
  return {
    languageModel: (id) => sdk.languageModel(id),
    chat: (id) => (sdk.chat ? sdk.chat(id) : sdk.languageModel(id)),
  };
}

export const provider = createProvider;
export const create = createProvider;