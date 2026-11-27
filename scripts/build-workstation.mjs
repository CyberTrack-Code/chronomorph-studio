import { cp, mkdir, writeFile } from "node:fs/promises";
import { build } from "esbuild";

const dir = new URL("../.next/workstation/", import.meta.url);
await mkdir(dir, { recursive: true });
await Promise.all([
  cp(new URL("../public/demo/reference.webp", import.meta.url), new URL("portrait.webp", dir)),
  cp(new URL("../public/vision/", import.meta.url), new URL("vision/", dir), { recursive: true }),
  writeFile(new URL("index.html", dir), [
    "<!doctype html>", "<html lang=\"en\">", "<head><meta charset=\"utf-8\">",
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
    "<title>ChronoMorph Studio</title>", "<link rel=\"stylesheet\" href=\"/studio.css\">",
    "<script src=\"/studio.js\" defer></script></head>",
    "<body><div id=\"workstation\"></div></body></html>",
  ].join("\n")),
  build({
    entryPoints: ["components/workstation.tsx"], outfile: ".next/workstation/studio.js", bundle: true,
    jsx: "automatic", platform: "browser", target: "es2022",
    define: { "process.env.NODE_ENV": '"production"' }, legalComments: "inline",
  }),
  build({
    entryPoints: ["scripts/workstation-host.ts"], outfile: ".next/workstation-host.mjs", bundle: true,
    platform: "node", packages: "external", format: "esm", target: "node24",
  }),
]);
