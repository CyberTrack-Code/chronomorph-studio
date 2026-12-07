import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync } from "node:fs";
import { request } from "node:http";
import { isAbsolute, resolve } from "node:path";
import { createInterface } from "node:readline";
import { hdAnchor, hdBootLimit, hdGarment } from "../lib/workstation-hd";

const workerStages = ["preparing", "denoising", "decoding", "verifying"] as const;
export type HdStage = typeof workerStages[number];
const outcomes = ["anchor", "garment", "rocm", "assets", "verification", "memory", "runtime"] as const;
type ChildOutcome = typeof outcomes[number];
const proofs = () => randomBytes(32);
const adapterCeilingMiB = 13_500;

export function exceedsAdapterBudget(usedMiB: number, admissionHeadroomMiB: number) {
  return usedMiB > adapterCeilingMiB || admissionHeadroomMiB < 1024;
}

function diagnostic(line: string) {
  if (process.env.CHRONOMORPH_HD_DIAGNOSTICS === "1" && line.startsWith("trace ") && line.length < 750)
    process.stderr.write(line + "\n");
}

function launch(executable: string, args: string[], signal: AbortSignal, mask?: string, sandbox = false) {
  signal.throwIfAborted();
  const env: NodeJS.ProcessEnv = { NODE_ENV: process.env.NODE_ENV, SystemRoot: process.env.SystemRoot, WINDIR: process.env.WINDIR,
    TEMP: process.env.TEMP, TMP: process.env.TMP, USERPROFILE: process.env.USERPROFILE,
    LOCALAPPDATA: process.env.LOCALAPPDATA };
  if (mask !== undefined) env.HIP_VISIBLE_DEVICES = mask;
  if (sandbox) {
    env.CHRONOMORPH_HD_PROFILE = process.env.CHRONOMORPH_HD_PROFILE;
    env.CHRONOMORPH_HD_CACHE = process.env.CHRONOMORPH_HD_CACHE;
  }
  const processChild = spawn(executable, args, {
    env, signal: sandbox ? undefined : signal, windowsHide: true, stdio: ["pipe", "pipe", "pipe"],
  });
  const exited = new Promise<number | null>(done => processChild.once("close", done));
  if (sandbox) {
    let force: ReturnType<typeof setTimeout> | undefined;
    const cancel = () => {
      processChild.stdin.end();
      force = setTimeout(() => processChild.kill(), 6000);
    };
    signal.addEventListener("abort", cancel, { once: true });
    void exited.then(() => {
      signal.removeEventListener("abort", cancel);
      if (force) clearTimeout(force);
    });
  }
  processChild.on("error", () => {});
  processChild.stdin.on("error", () => {});
  if (!sandbox) processChild.stderr.resume();
  return { processChild, exited };
}

const pythonArgs = ["-E", "-s", "-B", "-u", "-m", "renderer.hd_worker"];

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

function receivePipe(child: ChildProcessWithoutNullStreams, rgb: number) {
  return new Promise<{ pixels: Buffer; kind: ChildOutcome }>((done, failed) => {
    const packet = Buffer.alloc(1 + rgb);
    let offset = 0, overflow = false;
    child.stdout.on("data", (chunk: Buffer) => {
      if (offset + chunk.length > packet.length) overflow = true;
      else if (!overflow) offset += chunk.copy(packet, offset);
      chunk.fill(0);
    });
    child.stdout.once("close", () => {
      const kind = outcomes[packet[0]];
      if (overflow || offset !== packet.length || !kind) {
        packet.fill(0);
        failed(Error("The inherited GPU reply was incomplete."));
      } else done({ pixels: packet.subarray(1), kind });
    });
  });
}

function adapterSample(line: string) {
  const sample: unknown = JSON.parse(line);
  if (!Array.isArray(sample) || sample.length !== 3 ||
      !/^luid_0x[0-9a-f]{8}_0x[0-9a-f]{8}_phys_0$/.test(sample[0]) ||
      !Number.isInteger(sample[1]) || sample[1] < 0 || sample[1] > 65_536 ||
      !Number.isInteger(sample[2]) || Math.abs(sample[2]) > 65_536) {
    throw Error("Malformed local adapter telemetry.");
  }
  return sample as [string, number, number];
}

export async function runHd(input: Buffer, flags: number, target: Uint8Array, origin: string, signal: AbortSignal,
  progress: (phase: HdStage) => void, samplePeak: (peakMiB: number) => void) {
  const native = process.env.CHRONOMORPH_MEDIA_LAUNCHER;
  const pairProbe = process.env.CHRONOMORPH_HD_PAIR_PROBE === "1";
  const override = process.env.CHRONOMORPH_HD_PYTHON;
  const candidates = native ? [resolve(".runtime", "hd-offline", "python", "python.exe")] : override ? [override] :
    [resolve(".runtime", "python", "python.exe"), resolve(".venv", "Scripts", "python.exe")];
  const python = candidates
    .filter((path): path is string => !!path && isAbsolute(path))
    .find(existsSync);
  const fallback = (kind: "anchor" | "garment" | "runtime" | "watchdog") => ({ pixels: Buffer.from(target), kind });
  if (native && (flags & (hdAnchor | hdGarment))) return fallback(flags & hdAnchor ? "anchor" : "garment");
  if (native && (!process.env.CHRONOMORPH_HD_PROFILE || !process.env.CHRONOMORPH_HD_CACHE)) return fallback("runtime");
  if (!python) return fallback(flags & hdAnchor ? "anchor" : flags & hdGarment ? "garment" : "runtime");
  const deadline = AbortSignal.timeout(150_000);
  const meterFault = new AbortController();
  const lease = AbortSignal.any([signal, deadline, meterFault.signal]);
  const bearer = proofs(), csrf = proofs();
  let active: ReturnType<typeof launch> | undefined;
  let meter: ReturnType<typeof launch> | undefined;
  let heartbeat: ReturnType<typeof setInterval> | undefined;
  let stoppingMeter = false;
  let phase: HdStage = "preparing";
  const torchFinal: Partial<Record<"torchFinalAllocatedBytes" | "torchFinalReservedBytes", number>> = {};
  let torchExit = false, jobReleased = false, processJoined = false, noSocketAttempts = false;
  let memory: { adapter: string; baselineMiB: number; admissionHeadroomMiB: number;
    minimumHeadroomMiB: number; peakMiB: number; totalMiB: number; samples: number;
    phasePeaksMiB: Partial<Record<HdStage, number>> } | undefined;
  let result: Awaited<ReturnType<typeof post>> | undefined;
  try {
    let identity;
    let ordinal;
    if (!(flags & (hdAnchor | hdGarment))) {
      active = launch(python, [...pythonArgs, "--probe"], lease);
      const line = await firstLine(active.processChild);
      if (await active.exited !== 0 || line.length > 2048) throw Error("The ROCm discovery probe failed.");
      const result = JSON.parse(line);
      if (!Number.isInteger(result.ordinal) || result.ordinal < 0 || result.ordinal > 31 || !result.identity) {
        throw Error("The ROCm discovery result was invalid.");
      }
      ({ identity, ordinal } = result);
      diagnostic("trace fresh ROCm discovery selected ordinal " + ordinal);
    }
    const observe = (line: string) => {
      if (workerStages.includes(line as HdStage)) { phase = line as HdStage; progress(phase); }
      const peak = /^trace vram=\{[^\r\n]*"peakMiB":([1-9][0-9]{0,5})[,}]/.exec(line);
      if (peak) samplePeak(Number(peak[1]));
      const final = /^trace torch_final=\{"torchFinalAllocatedBytes":([0-9]+),"torchFinalReservedBytes":([0-9]+)\}$/.exec(line);
      if (final) {
        torchFinal.torchFinalAllocatedBytes = Number(final[1]);
        torchFinal.torchFinalReservedBytes = Number(final[2]);
      }
      if (line === 'trace torch_exit={"torchFinalAllocatedBytes":0,"torchFinalReservedBytes":0}') torchExit = true;
      if (line === "trace restricted_job_released") jobReleased = true;
      if (line.startsWith("trace restricted_process_exit=0x00000000 ")) processJoined = true;
      if (line === "trace restricted_socket_attempts=0") noSocketAttempts = true;
      diagnostic(line);
    };
    if (native) {
      // A telemetry-only child owns the Windows counter that the AppContainer
      // cannot open. The only input it receives is the selected PCI address.
      if (!Array.isArray(identity.pci) || identity.pci.length !== 3 || identity.pci[0] !== 0) {
        throw Error("Invalid PCI address in the ROCm discovery result.");
      }
      meter = launch(python, [...pythonArgs, "--meter"], lease);
      let lastSample = 0;
      const settled = Promise.withResolvers<[string, number, number]>();
      const recent: number[] = [];
      const record = (line: string) => {
        try {
          const [adapter, used, headroom] = adapterSample(line);
          memory ??= { adapter, baselineMiB: used, admissionHeadroomMiB: headroom,
            minimumHeadroomMiB: headroom, peakMiB: 0, totalMiB: 0, samples: 0, phasePeaksMiB: {} };
          if (adapter !== memory.adapter) throw Error("The sampled Windows adapter changed.");
          lastSample = performance.now();
          memory.samples++;
          memory.totalMiB += used;
          memory.peakMiB = Math.max(memory.peakMiB, used);
          memory.minimumHeadroomMiB = Math.min(memory.minimumHeadroomMiB, headroom);
          memory.phasePeaksMiB[phase] = Math.max(memory.phasePeaksMiB[phase] ?? 0, used);
          if (exceedsAdapterBudget(used, headroom)) meterFault.abort("memory");
          if (pairProbe) {
            recent.push(used);
            if (recent.length > 12) recent.shift();
            if (recent.length === 12 && Math.max(...recent) - Math.min(...recent) <= 8)
              settled.resolve([adapter, used, headroom]);
          }
          return memory;
        } catch { meterFault.abort("telemetry"); }
      };
      void meter.exited.then(() => { if (!stoppingMeter) meterFault.abort("telemetry"); });
      const firstSample = firstLine(meter.processChild, record);
      meter.processChild.stdin.write(JSON.stringify([identity.pci[1], identity.pci[2], 0]) + "\n");
      const admission = record(await firstSample);
      memory = admission;
      lease.throwIfAborted();
      if (!admission) throw Error("The local adapter meter could not start.");
      heartbeat = setInterval(() => { if (performance.now() - lastSample > 1000) meterFault.abort("telemetry"); }, 250);
      if (pairProbe) {
        let timer: ReturnType<typeof setTimeout> | undefined;
        const stopWaiting = () => settled.reject(lease.reason);
        try {
          lease.addEventListener("abort", stopWaiting, { once: true });
          timer = setTimeout(() => settled.reject(Error("The paired adapter baseline did not settle.")), 8_000);
          const [, baseline, headroom] = await settled.promise;
          lease.throwIfAborted();
          admission.baselineMiB = baseline;
          admission.admissionHeadroomMiB = headroom;
          diagnostic(`trace paired_settled=${baseline}`);
        } finally {
          lease.removeEventListener("abort", stopWaiting);
          clearTimeout(timer);
        }
      }
      active = launch(native, ["--hd-render"], lease, ordinal?.toString(), true);
      const readiness = Promise.withResolvers<void>();
      let initialized = false;
      createInterface({ input: active.processChild.stderr, crlfDelay: Infinity }).on("line", line => {
        if (line === "trace native_gpu_ready") {
          initialized = true;
          readiness.resolve();
        }
        if (/^(Windows fatal exception:|Fatal Python error:|  File .*renderer[\\/]hd_[a-z]+\.py)/.test(line)) {
          diagnostic("trace restricted worker " + line.trim());
        }
        observe(line);
      });
      const ready = receivePipe(active.processChild, target.length);
      const boot = JSON.stringify({ identity, length: input.length,
        adapterMemory: [admission.baselineMiB, admission.admissionHeadroomMiB],
        ...(pairProbe ? { appearanceProbe: true } : {}),
      }) + "\n";
      if (Buffer.byteLength(boot) > hdBootLimit) throw Error("The native GPU boot record exceeds its limit.");
      active.processChild.stdin.write(boot);
      // Failed GPU initialization consumes only the adapter identity and framing.
      await Promise.race([readiness.promise, ready.then(reply => {
        if (!initialized) reply.pixels.fill(0);
        throw Error("Unexpected preflight result.");
      })]);
      lease.throwIfAborted();
      active.processChild.stdin.write(input);
      result = await ready;
    } else {
      active = launch(python, pythonArgs, lease, ordinal?.toString());
      const ready = firstLine(active.processChild, observe);
      active.processChild.stdin.write(JSON.stringify({
        origin, identity, bearer: bearer.toString("base64url"), csrf: csrf.toString("base64url"),
      }) + "\n");
      const line = await ready;
      if (!/^[1-9][0-9]{0,4}$/.test(line) || Number(line) > 65535) throw Error("Invalid private worker port.");
      diagnostic("trace Python loopback worker ready");
      result = await post(Number(line), origin, bearer, csrf, input, target.length, lease);
    }
    if (await active.exited !== 0) throw Error("The local Python worker stopped unexpectedly.");
    lease.throwIfAborted();
    if (native && (!jobReleased || !processJoined || !noSocketAttempts)) {
      throw Error("The restricted worker did not provide its cleanup receipt.");
    }
    if (native && result.kind === "rocm" && (!torchExit ||
        torchFinal.torchFinalAllocatedBytes !== 0 || torchFinal.torchFinalReservedBytes !== 0)) {
      throw Error("The restricted worker did not release its GPU tensors and workspace.");
    }
    return result;
  } catch (error) {
    result?.pixels.fill(0);
    signal.throwIfAborted();
    diagnostic("trace HD termination " + JSON.stringify({ deadline: deadline.aborted,
      meter: meterFault.signal.reason ?? null, error: error instanceof Error ? error.name : "unknown" }));
    if (meterFault.signal.reason === "memory") return { pixels: Buffer.from(target), kind: "memory" as const };
    return fallback(flags & hdAnchor ? "anchor" : flags & hdGarment ? "garment" : deadline.aborted ? "watchdog" : "runtime");
  } finally {
    if (active) {
      active.processChild.stdin.end();
      if (!native && active.processChild.exitCode === null) active.processChild.kill();
      await active.exited;
    }
    if (heartbeat) clearInterval(heartbeat);
    if (meter) {
      stoppingMeter = true;
      meter.processChild.stdin.end();
      if (meter.processChild.exitCode === null) meter.processChild.kill();
      await meter.exited;
    }
    if (memory) {
      const { totalMiB, ...summary } = memory;
      samplePeak(summary.peakMiB);
      diagnostic("trace vram=" + JSON.stringify({ ...summary,
        meanMiB: Math.round(totalMiB * 100 / summary.samples) / 100, ...torchFinal }));
    }
    bearer.fill(0);
    csrf.fill(0);
  }
}
