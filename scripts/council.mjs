import fs from "node:fs";

const args = process.argv.slice(2);
const alias = args.at(0);
const promptFile = args.at(1) || ".tmp_agy_prompt.txt";
const prompt = fs.readFileSync(promptFile, "utf8");
if (!prompt.trim() || prompt.length >= 11_000 || Buffer.byteLength(prompt, "utf8") >= 11_000) {
  throw new Error("Council packets must be under 11,000 characters and UTF-8 bytes.");
}

const map = {
  sonnet: "anthropic/claude-sonnet-5.5",
  neon: "google/gemini-4-neon",
  deepseek: "deepseek/deepseek-v4.1-flash"
};
const model = Object.hasOwn(map, alias) ? map[alias] : undefined;
if (!model) throw new Error("Choose sonnet, neon, or deepseek.");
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
    max_tokens: 2200,
    reasoning: alias === "deepseek" ? { enabled: false } : { effort: "low" },
    provider: { max_price: { prompt: 10, completion: 40 } },
    messages: [{ role: "user", content: prompt }]
  })
});
const data = await res.json();
if (!res.ok) throw new Error(JSON.stringify(data));
if (data.model !== model && !data.model?.startsWith(model + "-")) {
  throw new Error("OpenRouter returned an unexpected model ID.");
}
const answer = data.choices?.at(0)?.message?.content?.trim();
if (Number.isFinite(data.usage?.cost)) process.stderr.write("OpenRouter cost USD " + data.usage.cost + "\n");
if (!answer) throw new Error("The reviewer returned no usable text (" + (data.choices?.at(0)?.finish_reason ?? "unknown") + ").");
process.stdout.write(answer + "\n");
