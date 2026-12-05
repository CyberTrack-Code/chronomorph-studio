import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { copyFile, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { promisify } from "node:util";
import { runHd } from "../scripts/hd-child";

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
    for (const mode of ["valid", "truncated", "invalid-discriminator", "overlong"]) {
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
