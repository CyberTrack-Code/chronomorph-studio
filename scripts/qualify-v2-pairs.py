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
    captures = {}
    logged_baselines = {}
    fixture = False
    attempt = (0, 0)
    for line in lines:
        if line == "Native v2 pair fixture subtropical-high-uv 420 660 1000 -1000 exposure=750":
            fixture = True
        start = re.fullmatch(r"Native v2 pair attempt ([1-3]) ([1-3])", line)
        if start:
            attempt = tuple(map(int, start.groups()))
        baseline = re.fullmatch(r"Native v2 pair baseline ([1-3]) ([1-3]) (\d+) (\d+)", line)
        if baseline:
            pair, number, a, b = map(int, baseline.groups())
            logged_baselines[pair, number] = (a, b)
        begin = re.fullmatch(r"Native v2 pair trial ([0-6]) (neutral|scenario)", line)
        if begin:
            row = {"trial": int(begin[1]), "mode": begin[2], "pair": attempt[0], "attempt": attempt[1]}
            trials.append(row)
            captures.setdefault(attempt, []).append(row)
        if not trials:
            continue
        row = trials[-1]
        if line.startswith("trace paired_appearance="):
            row["appearance"] = json.loads(line.partition("=")[2])
        if line.startswith("trace paired_settled="):
            row["settledMiB"] = int(line.partition("=")[2])
        if line.startswith("trace vram="):
            row["memory"] = json.loads(line.partition("=")[2])
        if line == 'trace torch_exit={"torchFinalAllocatedBytes":0,"torchFinalReservedBytes":0}':
            row["torchExit"] = True
        if re.match(r'Native v2 pair result [0-6] "Generated HD illustration', line):
            row["accepted"] = True

    failures = []
    if not fixture or [(row["trial"], row["mode"]) for row in captures.get((0, 0), [])] != [(0, "neutral")]:
        failures.append("Missing full-signal fixture or neutral warmup.")
    sequence = [(row["pair"], row["attempt"]) for row in trials]
    if sequence != sorted(sequence) or set(logged_baselines) != set(captures) - {(0, 0)}:
        failures.append("The recorded capture and baseline sequence is incomplete or out of order.")
    for row in trials:
        memory = row.get("memory", {})
        if (not row.get("accepted") or not row.get("torchExit") or "appearance" not in row
                or not 0 < memory.get("peakMiB", 0) <= 13500
                or memory.get("admissionHeadroomMiB", 0) < 1024 or memory.get("minimumHeadroomMiB", 0) < 1024
                or row.get("settledMiB", -1) != memory.get("baselineMiB")
                or any(memory.get(field) != 0 for field in ("torchFinalAllocatedBytes", "torchFinalReservedBytes"))):
            failures.append(f"Trial {row['trial']} missed a render, cleanup, memory, or appearance gate.")
    adapters = {row.get("memory", {}).get("adapter") for row in trials}
    if len(adapters) != 1 or None in adapters:
        failures.append("All trials, including warmup and recaptures, must use the same adapter.")
    if failures:
        return {"trials": trials, "pairs": [], "failures": failures}
    q = compile_extrinsic(420, 660, Scenario(1, 1000, -1000))
    pairs = []
    for pair in range(1, 4):
        modes = ("scenario", "neutral") if pair == 2 else ("neutral", "scenario")
        expected = list(zip(range(pair * 2 - 1, pair * 2 + 1), modes, strict=True))
        attempts = [key for key in captures if key[0] == pair]
        if not attempts or attempts != [(pair, i) for i in range(1, len(attempts) + 1)]:
            failures.append(f"Pair {pair} has no complete ordered capture.")
            continue
        valid = True
        for key in attempts:
            rows = captures[key]
            if [(row["trial"], row["mode"]) for row in rows] != expected:
                failures.append(f"Pair {pair} attempt {key[1]} changed the alternating sequence.")
                valid = False
                break
            bases = tuple(row["memory"]["baselineMiB"] for row in rows)
            if (logged_baselines.get(key) != bases or (abs(bases[0] - bases[1]) <= 16) != (key == attempts[-1])):
                failures.append(f"Pair {pair} attempt {key[1]} violated the settled baseline or retry rule.")
                valid = False
                break
        if not valid:
            continue
        neutral, scenario = sorted(captures[attempts[-1]], key=lambda row: row["mode"])
        a, b = neutral["memory"], scenario["memory"]
        baseline = abs(a["baselineMiB"] - b["baselineMiB"])
        peak = abs(a["peakMiB"] - b["peakMiB"])
        if baseline > 16 or peak > 64 or a["adapter"] != b["adapter"]:
            failures.append(f"Pair {pair} missed matched baseline, peak, or adapter criteria.")
        first, second = neutral["appearance"], scenario["appearance"]
        target = [x - y for x, y in zip(second["target"], first["target"], strict=True)]
        actual = [x - y for x, y in zip(second["hd"], first["hd"], strict=True)]
        ratios = [measured / expected if abs(expected) >= .004 else None
                  for expected, measured in zip(target, actual, strict=True)]
        if not any(ratio is not None for ratio in ratios):
            failures.append(f"Pair {pair} did not exercise the >= 0.004 directional band.")
        receipt = {"pair": pair, "attempts": len(attempts), "baselineDeltaMiB": baseline, "peakDeltaMiB": peak,
                   "targetDelta": target, "hdDelta": actual, "directionalRatios": ratios}
        try:
            receipt["lowSignal"] = qualification_appearance(
                first["target"], second["target"], first["hd"], second["hd"], q)
        except FaceError as error:
            failures.append(f"Pair {pair} failed causal verification: {error}")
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
