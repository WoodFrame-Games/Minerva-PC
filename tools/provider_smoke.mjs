// Smoke test for the OpenCode provider module.
//
// The module lives outside this repo (C:/Work/gigachat-native-provider)
// and OpenCode loads it directly, so a broken export breaks the GUI with
// no other signal. This runs the initialization paths the way OpenCode
// does - model(), createProvider(), a real request - and fails loudly.
//
//   node tools/provider_smoke.mjs [module-path]
//
// The module is loaded from its live path by default; pass a path to test
// another copy.
import fs from "node:fs";

const modulePath = process.argv[2]
  || "file:///C:/Work/gigachat-native-provider/index.js";

let mod;
try {
  mod = await import(modulePath);
  console.log("module loads:", modulePath);
} catch (err) {
  console.log("FAIL module load:", err.message);
  process.exit(1);
}

for (const name of ["model", "createProvider", "provider", "create"]) {
  if (typeof mod[name] !== "function") {
    console.log(`FAIL export ${name} is ${typeof mod[name]}`);
    process.exit(1);
  }
}
console.log("exports: model, createProvider, provider, create - ok");

const modeFile = "C:/Work/gigachat-native-provider/mode.txt";
const modeBefore = fs.existsSync(modeFile)
  ? fs.readFileSync(modeFile, "utf8").trim()
  : "";

const cases = [
  ["model() plain", () => mod.model("qwen4", {})],
  ["model() with mode", () => mod.model("qwen4", { mode: "interactive" })],
  ["createProvider()", () => mod.createProvider({})],
  ["createProvider() with mode", () => mod.createProvider({ mode: "session" })],
  ["provider alias", () => mod.provider({})],
];
for (const [label, fn] of cases) {
  try {
    fn();
    console.log(`OK   ${label}`);
  } catch (err) {
    console.log(`FAIL ${label}: ${err.message}`);
    process.exit(1);
  }
}

// the request path: the server must be up, otherwise skip with a notice
try {
  const sdk = mod.createProvider({});
  const lm = sdk.languageModel("qwen4");
  const res = await lm.doGenerate({
    prompt: [{ role: "user", content: [{ type: "text", text: "Say hi in two words." }] }],
  });
  const text = (res.content || []).map((c) => c.text || "").join("");
  if (!text.trim()) {
    console.log("FAIL empty answer from the provider");
    process.exit(1);
  }
  console.log("request OK:", JSON.stringify(text));
} catch (err) {
  console.log("request skipped/failed:", err.message);
  console.log("(the engine has to be up - start the provider or run the serve script)");
  process.exit(1);
}

// leave the live provider in the mode it was in
if (modeBefore && fs.existsSync(modeFile)
    && fs.readFileSync(modeFile, "utf8").trim() !== modeBefore) {
  fs.writeFileSync(modeFile, modeBefore);
  // stop the server too, so the next request brings it back in the
  // restored mode
  try {
    const pid = fs.readFileSync(
      "C:/Work/gigachat-native-provider/server.pid", "utf8").trim();
    if (pid && /^\d+$/.test(pid)) {
      const { spawn } = await import("node:child_process");
      spawn("taskkill", ["/F", "/PID", pid], { windowsHide: true });
    }
  } catch {}
  console.log("restored mode file to", modeBefore);
}
console.log("mode file:", fs.existsSync(modeFile)
  ? fs.readFileSync(modeFile, "utf8").trim() : "(none)");
