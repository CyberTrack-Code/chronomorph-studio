import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { copyFile, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { promisify } from "node:util";
import { runHd } from "../scripts/hd-child";
import { hdAnchor, hdBootLimit, hdDepth, hdFrameLimit, hdGarment, hdHeaderSize, hdHeaderSizeV2,
  freezeHdFrame, validateHdFrame, validateHdHeader } from "../lib/workstation-hd";
import { neutralEdits } from "../lib/workstation-controls";
import extrinsicGolden from "./fixtures/extrinsic-v1.json";

test("CMH1 and CMH2 share the exact raster layout with version-specific bounds", () => {
  const rgb = 3 * 1024 ** 2;
  assert.deepEqual([hdHeaderSize, hdHeaderSizeV2, hdHeaderSize + 2 * rgb, hdHeaderSizeV2 + 2 * rgb,
    hdFrameLimit - 8, hdFrameLimit, hdBootLimit, hdFrameLimit + hdBootLimit], extrinsicGolden.wire);
  for (const flags of [0, hdDepth]) {
    const image = { width: 1024, height: 1024, data: new Uint8ClampedArray(4 * 1024 ** 2) } as ImageData;
    const depth = flags ? new Uint8Array(1024 ** 2) : undefined;
    const packet = freezeHdFrame(image, image, 144, 1020, 789, flags, neutralEdits,
      { preset: 4, uv: 1000, routine: -1000 }, depth);
    const v1 = Buffer.concat([packet.subarray(0, hdHeaderSize), packet.subarray(hdHeaderSizeV2)]);
    v1.write("CMH1");
    const legacy = validateHdFrame(v1), current = validateHdFrame(packet);
    assert.deepEqual(legacy.scenario, { preset: 0, uv: 0, routine: 0 });
    assert.deepEqual(current.scenario, { preset: 4, uv: 1000, routine: -1000 });
    assert.equal(legacy.target.every((v, i) => v === current.target[i]), true);
    for (const [bytes, size] of [[v1, hdHeaderSize], [packet, hdHeaderSizeV2]] as const) {
      const prefix = bytes.subarray(0, size);
      assert.throws(() => validateHdHeader(prefix, bytes.length - 1));
      assert.throws(() => validateHdHeader(prefix, bytes.length + 1));
      assert.throws(() => validateHdHeader(prefix.subarray(0, size - 1), bytes.length));
    }
    for (const [offset, rhs] of [[60, 5], [61, 0], [62, 128], [64, 127], [67, 1], [3, 0x31]]) {
      const previous = packet[offset];
      packet[offset] = rhs;
      assert.throws(() => validateHdFrame(packet));
      packet[offset] = previous;
    }
    assert.throws(() => freezeHdFrame(image, image, 144, 1020, 789, hdGarment, neutralEdits, { preset: 1, uv: 0, routine: 0 }));
    // Declaring an anchor requires pixel equality, regardless of recipe.
    const view = new DataView(packet.buffer);
    view.setUint16(16, hdAnchor);
    packet[hdHeaderSizeV2 + rgb] = 1;
    assert.throws(() => validateHdFrame(packet));
  }
});

test("native render receiver rejects truncated, corrupt and overlong subprocess frames", {
  skip: process.platform !== "win32", timeout: 60_000,
}, async () => {
  const root = process.cwd(), temp = await realpath(tmpdir());
  const work = await mkdtemp(join(temp, "chronomorph-ipc-"));
  const environment = ["CHRONOMORPH_MEDIA_LAUNCHER", "CHRONOMORPH_HD_PROFILE", "CHRONOMORPH_HD_CACHE"] as const;
  const previous = environment.map(name => process.env[name]);
  try {
    for (const name of ["HdIpcFixture.csproj", "Program.cs"]) {
      await copyFile(resolve(root, "tests/fixtures/hd-ipc", name), join(work, name));
    }
    await promisify(execFile)("dotnet", ["build", "HdIpcFixture.csproj", "--nologo", "-o", "bin-fixture",
      "-p:NuGetAudit=false"], { cwd: work, windowsHide: true, timeout: 40_000 });
    const executable = join(work, "bin-fixture", "HdIpcFixture.exe");
    const python = join(work, ".runtime", "hd-offline", "python");
    await mkdir(python, { recursive: true });
    for (const name of ["HdIpcFixture.dll", "HdIpcFixture.deps.json", "HdIpcFixture.runtimeconfig.json"]) {
      await copyFile(join(work, "bin-fixture", name), join(python, name));
    }
    await copyFile(executable, join(python, "python.exe"));
    process.chdir(work);
    process.env.CHRONOMORPH_MEDIA_LAUNCHER = executable;
    process.env.CHRONOMORPH_HD_PROFILE = "ipc-fixture";
    process.env.CHRONOMORPH_HD_CACHE = work;
    const target = Buffer.from("123456789");
    for (const mode of ["valid", "truncated", "invalid-discriminator", "overlong", "missing-audit", "dirty-audit", "unjoined"]) {
      await writeFile("case.txt", mode);
      const result = await runHd(Buffer.alloc(9), 0, target, "http://127.0.0.1:1",
        AbortSignal.timeout(8000), () => {}, () => {});
      const [observedMode, pid] = (await readFile("worker.pid", "utf8")).split(" ");
      assert.equal(observedMode, mode);
      const worker = Number(pid);
      assert.ok(Number.isInteger(worker) && worker > 0);
      assert.throws(() => process.kill(worker, 0), { code: "ESRCH" });
      assert.notStrictEqual(result.pixels, target);
      const valid = mode === "valid";
      assert.equal(result.kind, valid ? "rocm" : "runtime");
      assert.deepEqual(result.pixels, valid ? Buffer.from("ABCDEFGHI") : target);
      console.log(JSON.stringify({ ipc: mode, published: result.kind, frozenFallbackExact: !valid, workerJoined: true }));
      result.pixels.fill(0);
    }
  } finally {
    process.chdir(root);
    environment.forEach((name, index) => {
      if (previous[index] === undefined) delete process.env[name];
      else process.env[name] = previous[index];
    });
    assert.ok((await realpath(work)).startsWith(join(temp, "chronomorph-ipc-")));
    await rm(work, { recursive: true, force: true });
  }
});
