import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync } from "node:fs";
import { request } from "node:http";
import { isAbsolute, resolve } from "node:path";
import { createInterface } from "node:readline";
import { hdAnchor, hdGarment } from "../lib/workstation-hd";

const workerStages = ["preparing", "denoising", "decoding", "verifying"] as const;
export type HdStage = typeof workerStages[number];
const outcomes = ["anchor", "garment", "rocm", "assets", "verification", "memory", "runtime"] as const;
type ChildOutcome = typeof outcomes[number];
const proofs = () => randomBytes(32);

function diagnostic(line: string) {
  if (process.env.CHRONOMORPH_HD_DIAGNOSTICS === "1" && line.startsWith("trace ") && line.length < 750)
    process.stderr.write(line + "\n");
}

function launch(python: string, extra: string[], signal: AbortSignal, mask?: string) {
  signal.throwIfAborted();
  const env: NodeJS.ProcessEnv = { NODE_ENV: process.env.NODE_ENV, SystemRoot: process.env.SystemRoot, WINDIR: process.env.WINDIR,
    TEMP: process.env.TEMP, TMP: process.env.TMP, USERPROFILE: process.env.USERPROFILE,
    LOCALAPPDATA: process.env.LOCALAPPDATA };
  if (mask !== undefined) env.HIP_VISIBLE_DEVICES = mask;
  const processChild = spawn(python, ["-E", "-s", "-u", "-m", "renderer.hd_worker", ...extra], {
    env, signal, windowsHide: true, stdio: ["pipe", "pipe", "pipe"],
  });
  const exited = new Promise<number | null>(done => processChild.once("close", done));
  processChild.on("error", () => {});
  processChild.stdin.on("error", () => {});
  processChild.stderr.resume();
  return { processChild, exited };
}

function firstLine(child: ChildProcessWithoutNullStreams, extra?: (line: string) => void) {
  const stream = createInterface({ input: child.stdout, crlfDelay: Infinity });
  return new Promise<string>((done, failed) => {
    stream.once("close", () => failed(Error("The local Python worker did not start.")));
    stream.once("line", line => {
      if (extra) stream.on("line", extra);
      done(line);
    });
  });
}

function post(port: number, origin: string, bearer: Buffer, csrf: Buffer, input: Buffer, rgb: number, signal: AbortSignal) {
  return new Promise<{ pixels: Buffer; kind: ChildOutcome }>((done, failed) => {
    const transfer = request({ host: "127.0.0.1", port, path: "/render", method: "POST", agent: false, signal,
      headers: {
        Origin: origin, Authorization: "Bearer " + bearer.toString("base64url"),
        "X-Worker-CSRF": csrf.toString("base64url"),
        "Content-Type": "application/octet-stream", "Content-Length": input.length,
      },
    }, response => {
      const kind = response.headers["x-hd-result"] as ChildOutcome;
      if (response.statusCode !== 200 || response.headers["content-type"] !== "application/octet-stream" ||
          response.headers["content-length"] !== String(rgb) || !outcomes.includes(kind)) {
        response.destroy();
        failed(Error("The local Python worker rejected the frame."));
        return;
      }
      const pixels = Buffer.alloc(rgb);
      let offset = 0, complete = false;
      response.on("data", (chunk: Buffer) => {
        if (offset + chunk.length <= rgb) offset += chunk.copy(pixels, offset);
        else response.destroy();
        chunk.fill(0);
      });
      response.on("end", () => {
        if (offset !== rgb) { response.destroy(); return; }
        complete = true;
        done({ pixels, kind });
      });
      response.on("close", () => {
        if (!complete) { pixels.fill(0); failed(Error("The local Python reply ended early.")); }
      });
      response.on("error", failed);
    });
    transfer.on("error", failed);
    transfer.end(input);
  });
}

export async function runHd(input: Buffer, flags: number, target: Uint8Array, origin: string, signal: AbortSignal,
  progress: (phase: HdStage) => void) {
  const override = process.env.CHRONOMORPH_HD_PYTHON;
  const candidates = override ? [override] : [resolve(".runtime", "python", "python.exe"), resolve(".venv", "Scripts", "python.exe")];
  const python = candidates
    .filter((path): path is string => !!path && isAbsolute(path))
    .find(existsSync);
  const fallback = (kind: "anchor" | "garment" | "runtime" | "watchdog") => ({ pixels: Buffer.from(target), kind });
  if (!python) return fallback(flags & hdAnchor ? "anchor" : flags & hdGarment ? "garment" : "runtime");
  const deadline = AbortSignal.timeout(150_000);
  const lease = AbortSignal.any([signal, deadline]);
  const bearer = proofs(), csrf = proofs();
  let active: ReturnType<typeof launch> | undefined;
  let result: Awaited<ReturnType<typeof post>> | undefined;
  try {
    let identity;
    let ordinal;
    if (!(flags & (hdAnchor | hdGarment))) {
      active = launch(python, ["--probe"], lease);
      const line = await firstLine(active.processChild);
      if (await active.exited !== 0 || line.length > 2048) throw Error("The ROCm discovery probe failed.");
      const result = JSON.parse(line);
      if (!Number.isInteger(result.ordinal) || result.ordinal < 0 || result.ordinal > 31 || !result.identity) {
        throw Error("The ROCm discovery result was invalid.");
      }
      ({ identity, ordinal } = result);
      diagnostic("trace fresh ROCm discovery selected ordinal " + ordinal);
    }
    active = launch(python, [], lease, ordinal?.toString());
    const ready = firstLine(active.processChild, line => {
      if (workerStages.includes(line as HdStage)) progress(line as HdStage);
      diagnostic(line);
    });
    active.processChild.stdin.write(JSON.stringify({
      origin, identity, bearer: bearer.toString("base64url"), csrf: csrf.toString("base64url"),
    }) + "\n");
    const line = await ready;
    if (!/^[1-9][0-9]{0,4}$/.test(line) || Number(line) > 65535) throw Error("Invalid private worker port.");
    diagnostic("trace Python loopback worker ready");
    result = await post(Number(line), origin, bearer, csrf, input, target.length, lease);
    if (await active.exited !== 0) throw Error("The local Python worker stopped unexpectedly.");
    lease.throwIfAborted();
    return result;
  } catch {
    result?.pixels.fill(0);
    signal.throwIfAborted();
    return fallback(flags & hdAnchor ? "anchor" : flags & hdGarment ? "garment" : deadline.aborted ? "watchdog" : "runtime");
  } finally {
    if (active) {
      active.processChild.stdin.end();
      if (active.processChild.exitCode === null) active.processChild.kill();
      await active.exited;
    }
    bearer.fill(0);
    csrf.fill(0);
  }
}
