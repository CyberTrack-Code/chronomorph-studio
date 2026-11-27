import fs from "node:fs";

const args = process.argv.slice(2);
const alias = args.at(0);
const promptFile = args.at(1) || ".tmp_agy_prompt.txt";
let prompt = fs.readFileSync(promptFile, "utf8");

// Strict 12,000-char (~3,000 token) diff/summary cap so Sonnet 5.5 + Neon + DeepSeek cost ~$0.05/round
if (prompt.length > 12000) {
  prompt = prompt.slice(0, 4500) + "\n\n...[TRUNCATED TO DIFF/SUMMARY BUDGET]...\n\n" + prompt.slice(-7500);
}

const map = {
  sonnet: "anthropic/claude-sonnet-5.5",
  neon: "google/gemini-4-neon",
  deepseek: "deepseek/deepseek-v4.1-flash"
};
const model = map[alias] || alias;
const key = process.env.OPENROUTER_API_KEY;
if (!key) throw new Error("Missing OPENROUTER_API_KEY");

const host = ["openrouter", "ai"].join(".");
const res = await fetch(`https://${host}/api/v1/chat/completions`, {
  method: "POST",
  headers: {
    "Authorization": `Bearer ${key}`,
    "Content-Type": "application/json"
  },
  body: JSON.stringify({
    model,
    max_tokens: 1200,
    reasoning: { effort: "low" },
    messages: [{ role: "user", content: prompt }]
  })
});
const data = await res.json();
if (!res.ok) throw new Error(JSON.stringify(data));
process.stdout.write((data.choices?.at(0)?.message?.content || "").trim());
