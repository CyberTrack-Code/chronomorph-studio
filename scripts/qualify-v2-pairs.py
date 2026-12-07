"""Evaluate the signed native canary's three alternating synthetic render pairs."""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from renderer.extrinsic_aging import Scenario, compile_extrinsic
from renderer.hd_verify import qualification_appearance
from renderer.math_core import FaceError


def evaluate(lines):
    trials = []
    for line in lines:
        begin = re.fullmatch(r"Native v2 pair trial ([0-6]) (neutral|scenario)", line)
        if begin:
            trials.append({"trial": int(begin[1]), "mode": begin[2]})
        if not trials:
            continue
        row = trials[-1]
        if line.startswith("trace paired_appearance="):
            row["appearance"] = json.loads(line.partition("=")[2])
        if line.startswith("trace vram="):
            row["memory"] = json.loads(line.partition("=")[2])
        if line == 'trace torch_exit={"torchFinalAllocatedBytes":0,"torchFinalReservedBytes":0}':
            row["torchExit"] = True
        if re.match(r'Native v2 pair result [0-6] "Generated HD illustration', line):
            row["accepted"] = True

    expected = ["neutral", "neutral", "scenario", "scenario", "neutral", "neutral", "scenario"]
    failures = []
    if [row["trial"] for row in trials] != list(range(7)) or [row["mode"] for row in trials] != expected:
        failures.append("Incomplete warmup or alternating-pair sequence.")
    for row in trials:
        memory = row.get("memory", {})
        if (not row.get("accepted") or not row.get("torchExit") or "appearance" not in row
                or not 0 < memory.get("peakMiB", 0) <= 13500
                or memory.get("admissionHeadroomMiB", 0) < 1024):
            failures.append(f"Trial {row['trial']} missed a render, cleanup, memory, or appearance gate.")
    if failures:
        return {"trials": trials, "pairs": [], "failures": failures}
    q = compile_extrinsic(420, 660, Scenario(4, 1000, -1000))
    pairs = []
    for index in range(3):
        neutral, scenario = sorted(trials[1 + index * 2:3 + index * 2], key=lambda row: row["mode"])
        a, b = neutral["memory"], scenario["memory"]
        baseline = abs(a["baselineMiB"] - b["baselineMiB"])
        peak = abs(a["peakMiB"] - b["peakMiB"])
        if baseline > 16 or peak > 64 or a["adapter"] != b["adapter"]:
            failures.append(f"Pair {index + 1} missed matched baseline, peak, or adapter criteria.")
        first, second = neutral["appearance"], scenario["appearance"]
        target = [x - y for x, y in zip(second["target"], first["target"], strict=True)]
        actual = [x - y for x, y in zip(second["hd"], first["hd"], strict=True)]
        receipt = {"pair": index + 1, "baselineDeltaMiB": baseline, "peakDeltaMiB": peak,
                   "targetDelta": target, "hdDelta": actual}
        try:
            receipt["lowSignal"] = qualification_appearance(
                first["target"], second["target"], first["hd"], second["hd"], q)
        except FaceError as error:
            failures.append(f"Pair {index + 1} failed causal verification: {error}")
        pairs.append(receipt)
    return {"trials": trials, "pairs": pairs, "failures": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_log", type=Path)
    args = parser.parse_args()
    payload = args.native_log.read_bytes()
    encoding = "utf-16" if payload.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    result = evaluate(payload.decode(encoding).splitlines())
    print(json.dumps(result, indent=2))
    sys.exit(bool(result["failures"]))
