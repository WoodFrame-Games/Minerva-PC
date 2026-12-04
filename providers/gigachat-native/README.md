# GigaChat/Qwen4 provider for OpenCode (MINERVA)

The module OpenCode loads through a `file://` npm spec:

```json
"gigachat-native": {
  "name": "Qwen4 (MINERVA GPU)",
  "npm": "file:///C:/Work/gigachat-native-provider/index.js",
  "options": { "baseURL": "http://127.0.0.1:8082/v1" },
  "models": { "qwen4": { "limit": { "context": 32768, "output": 4096 } } }
}
```

`llama-native` points at the same module and the same port - one engine,
two names. Keep them: old sessions reference the old provider id.

## Files

| file | what |
|---|---|
| `index.js` | the provider module: starts the engine on demand, keeps it alive, forwards OpenAI-style requests, injects `enable_thinking: false` |
| `minerva_serve.py` | the engine launcher: measures the KV geometry, picks the placement, applies the commit cap and the idle trim |
| `deploy.py` | copies the tracked sources to the live directory `C:/Work/gigachat-native-provider` |

The live directory is **not** versioned (OpenCode needs a real path for the
npm spec), so this folder is the source of truth:

```
python providers/gigachat-native/deploy.py          # deploy
python providers/gigachat-native/deploy.py --check  # only report diffs
node tools/provider_smoke.mjs                       # init paths + a real request
```

## Modes

| mode | ctx | KV | placement | batch | measured |
|---|---:|---|---|---|---|
| `interactive` | 32 768 | q8_0 | all experts host-side | 4096/2048 | prefill ~100 t/s, decode 9–10 t/s |
| `session` | 131 072 | q8_0 | all experts host-side | 2048/1024 | loads, decode not measured |
| `archive` | 1 048 576 | q4_0 | all experts host-side, **KV on host** | 256/128 | commit 11.9 GB, works |

Switching: put `"options": {"mode": "session"}` in `opencode.json` for the
provider. The provider writes `mode.txt` and stops the running server; the
next request respawns it in the new mode. `MINERVA_MODE` works the same way
for a manual start.

Overridable per environment: `MINERVA_CTX`, `MINERVA_NCMOE`, `MINERVA_KV`,
`MINERVA_UBATCH`, `MINERVA_BATCH`, `MINERVA_THREADS`, `MINERVA_TB`,
`MINERVA_WS_TARGET`, `MINERVA_LAZY`, `MINERVA_ALIAS`, `MINERVA_COMMIT_CAP`.

## Two traps that cost time

1. **`mode` is a const.** `const { baseURL, mode, ...rest } = settings`
   followed by `mode = ...` throws at initialization and the GUI only says
   *"This assignment will throw because \"mode\" is a constant"*. The
   destructured binding is renamed to `requestedMode`; the module-level
   `mode` is what the spawn uses.
2. **The host guard is not optional.** Starting a second 22+ GB engine next
   to a resident one froze a 32 GB box. `minerva_serve.py` refuses to start
   when the free RAM does not cover the model plus a margin.
