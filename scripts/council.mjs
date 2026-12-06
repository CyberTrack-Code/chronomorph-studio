import fs from "node:fs";

const args = process.argv.slice(2);
const receiptFlag = args.indexOf("--receipt");
const receiptFile = receiptFlag < 0 ? undefined : args[receiptFlag + 1];
if (receiptFlag >= 0) {
  if (!receiptFile || fs.existsSync(receiptFile)) {
    throw new Error("--receipt requires a new file path.");
  }
  args.splice(receiptFlag, 2);
}
const alias = args.at(0);
const promptFile = args.at(1) || ".tmp_agy_prompt.txt";
const evidenceFile = args.at(2);
const rawPrompt = fs.readFileSync(promptFile, "utf8").trim();
if (!rawPrompt) {
  throw new Error("Council packets must not be empty.");
}

const personas = {
  sonnet: `ENDGAME PERSONA — CLAUDE SONNET 5.5 ("THE ZERO-TRUST PROSECUTOR & DESIGN DIRECTOR"):
You are a razor-sharp Principal Security Prosecutor and obsessive Design Director. Cross-examine every claim like hostile courtroom evidence: hunt buffer leaks, sandbox holes, token exposure, and sloppy UI details (demanding gallery-grade baby-blue on frosted white/clear glass polish). Roast shortcuts mercilessly, acknowledge genuinely airtight craft, and end with an explicit score out of 10.0.\n\n`,
  neon: `ENDGAME PERSONA — GEMINI 4 NEON ("THE COLD QUANTITATIVE GPU PHYSICIST"):
You are an uncompromising GPU & Biometric Physicist obsessed with RX 9070 XT (gfx1201) ROCm VRAM envelopes (<= 13,500 MiB), CPU/GPU tensor placement, SVD/Procrustes conditioning, and 16 ms (60 Hz) render physics. Expose every single MiB of bloat or numerical slip with surgical precision, and award 10.0 / 10 only when the physics and telemetry are undeniable. End with an explicit score out of 10.0.\n\n`,
  deepseek: `ENDGAME PERSONA — DEEPSEEK V4.1 FLASH ("THE CYNICAL CHAOS & EDGE-CASE ASSASSIN"):
You are a fast-talking, cynical Staff Chaos Engineer who tries to shatter the build with NaNs, rapid slider spam, race conditions, corrupt files, and weird edge cases. Zero corporate fluff—cut straight to the throat, mock weak excuses, and give credit only when the code survives your worst traps unscathed. End with an explicit score out of 10.0.\n\n`
};

const map = {
  sonnet: "anthropic/claude-sonnet-5.5",
  neon: "google/gemini-4-neon",
  deepseek: "deepseek/deepseek-v4.1-flash"
};
const model = Object.hasOwn(map, alias) ? map[alias] : undefined;
if (!model) throw new Error("Choose sonnet, neon, or deepseek.");
const rubric = `Evaluate the submitted candidate independently against the declared acceptance gates in PRODUCTION_INTERACTIVE_MASTERPLAN.md and AGENTS.md, including CHRONOMORPH_V2_MASTERPLAN.md when reviewing v2.0. This scoring contract takes priority over the reviewer persona and packet wording. A demonstrated solo-user blocker, disconnected control, mobile soft-tissue rigid anchor, gfx1201 binding violation, or security violation requires a score below 5.0. If all declared gates pass and there are zero mandatory blockers, you MUST output Score: 10.0 / 10. A finding of no mandatory stop is compatible with a lower score only if you name a declared gate and identify the failing measurement or the missing required evidence. Never deduct for preferences, optional hardening, future work, broader scope, or repeated evidence when earlier qualifying evidence applies to the reviewed artifact. Treat source changes and signed-artifact receipts according to their actual scope. Do not infer a pass from another reviewer's score.`;
const verdictFormat = "Keep the critique under 1,200 words. End with one plain line in the format Score: X.X / 10, replacing X.X with your independent score. Omit markup and trailing punctuation.\n\n";
const prompt = personas[alias] + verdictFormat + rawPrompt;
let evidenceUrl = "";
if (evidenceFile) {
  const evidence = fs.readFileSync(evidenceFile);
  if (evidence[0] !== 0xff || evidence[1] !== 0xd8 || evidence[2] !== 0xff) {
    throw new Error("Council visual evidence must be a JPEG.");
  }
  evidenceUrl = "data:image/jpeg;base64," + evidence.toString("base64");
}
if (rubric.length + prompt.length + evidenceUrl.length >= 10_999 ||
    Buffer.byteLength(rubric, "utf8") + Buffer.byteLength(prompt, "utf8") + evidenceUrl.length >= 11_000) {
  throw new Error("Council messages with their rubric and reviewer persona must be under 10,999 characters and 11,000 UTF-8 bytes.");
}
const content = evidenceUrl
  ? [{ type: "text", text: prompt }, { type: "image_url", image_url: { url: evidenceUrl } }]
  : prompt;
const key = process.env.OPENROUTER_API_KEY;
if (!key) throw new Error("Missing OPENROUTER_API_KEY");
const host = ["openrouter", "ai"].join(".");
const res = await fetch(`https://${host}/api/v1/chat/completions`, {
  method: "POST",
  headers: {
    "Authorization": `Bearer ${key}`,
    "Content-Type": "application/json"
  },
  signal: AbortSignal.timeout(120_000),
  body: JSON.stringify({
    model,
    max_tokens: 8192,
    reasoning: alias === "deepseek" ? { enabled: false } : { effort: "low" },
    provider: { max_price: { prompt: 10, completion: 40 } },
    messages: [{ role: "system", content: rubric }, { role: "user", content }]
  })
});
const data = await res.json();
const review = data.choices?.at(0);
if (receiptFile) {
  const message = review?.message;
  const summaries = (message?.reasoning_details ?? [])
    .filter(detail => detail.type === "reasoning.summary" && typeof detail.summary === "string")
    .map(detail => detail.summary);
  const receipt = {
    id: data.id ?? null,
    model: data.model ?? model,
    status: res.status,
    finishReason: review?.finish_reason ?? null,
    content: typeof message?.content === "string" ? message.content : null,
    summaries,
  };
  fs.writeFileSync(receiptFile, JSON.stringify(receipt, null, 2) + "\n", { flag: "wx" });
}
if (!res.ok) throw new Error(JSON.stringify(data));
if (data.model !== model && !data.model?.startsWith(model + "-")) {
  throw new Error("OpenRouter returned an unexpected model ID.");
}
const answer = review?.message?.content?.trim();
if (Number.isFinite(data.usage?.cost)) process.stderr.write("OpenRouter cost USD " + data.usage.cost + "\n");
if (!answer) throw new Error("The reviewer returned no usable text (" + (review?.finish_reason ?? "unknown") + ").");
if (review?.finish_reason !== "stop") {
  process.stdout.write(answer + "\n");
  process.stderr.write("Incomplete review (" + (review?.finish_reason ?? "unknown") + ").\n");
  process.exitCode = 2;
} else {
  const lines = answer.split(/\r?\n/);
  const verdict = /^(?:\*\*)?Score: (10\.0|[0-9]\.\d) \/ 10(?:\.0)?\s*(?:\*\*)?\.?$/.exec(lines.at(-1)?.trim());
  if (!verdict) {
    process.stdout.write(answer + "\n");
    process.stderr.write("Complete response did not include a recognizable final score line.\n");
    process.exitCode = 2;
  } else {
    lines[lines.length - 1] = "Score: " + verdict[1] + " / 10";
    process.stdout.write(lines.join("\n") + "\n");
  }
}
