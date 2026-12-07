"""Bound the native backing at the fixed preview and atlas extents in a WPR GPU trace."""

import argparse
from datetime import datetime
import json
from pathlib import Path


MIB = 1024 ** 2


def events(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        event = json.loads(line)
        yield (event["id"], datetime.fromisoformat(event["ts"].replace("Z", "+00:00")).timestamp(), event["props"])


def evaluate(d3d, dxg, extent, mount=None, end=float("inf")):
    extents = {extent, (1024, 1024)}
    textures = [row for row in d3d if len(row[2]) >= 11 and tuple(row[2][5:7]) in extents]
    if mount is None:
        # Older traces lack the explicit mount mark. Locate the first upload
        # batch immediately preceding the fixed-size atlas creation.
        atlases = [t for event, t, p in textures if event == 12 and tuple(p[5:7]) == (1024, 1024) and p[4] == 0]
        batches = [[t for event, t, p in textures if event == 12 and tuple(p[5:7]) == extent
                    and p[4] == 3 and 0 < a - t < .05] for a in atlases]
        matches = [batch for batch in batches if len(batch) == 4]
        if len(matches) != 1:
            raise ValueError("The older trace has no unambiguous editable atlas upload batch.")
        mount = min(matches[0])
        mount_method = "atlas upload batch"
    else:
        mount_method = "browser WebGL mount timestamp"
    kernels = [(t, p) for event, t, p in dxg if event == 33 and len(p) > 22 and tuple(p[20:22]) in extents]
    paged_handles = {p[0] for event, _, p in dxg if event == 73}
    paged_allocations = {p[4] for event, _, p in dxg if event == 36 and p[3] in paged_handles}
    live = {}
    baseline = peak_default = peak_all = additions = 0
    unmatched = []
    for event, t, properties in textures:
        if t > end:
            break
        pointer, usage = properties[0], properties[4]
        if event == 12:
            matches = [(stamp, p) for stamp, p in kernels if p[20:22] == properties[5:7] and 0 <= t - stamp <= .002]
            if not matches:
                unmatched.append({"utc": t, "extent": properties[5:7], "usage": usage})
                continue
            match = max(matches, key=lambda row: row[0])
            kernels.remove(match)
            allocation = match[1]
            if allocation[12] not in paged_allocations:
                unmatched.append({"utc": t, "extent": properties[5:7], "usage": usage, "reason": "no page-in"})
            live[pointer] = (t >= mount, allocation[4], usage)
            additions += int(t >= mount)
        elif event == 13:
            live.pop(pointer, None)
        baseline = max(baseline, sum(size for new, size, usage in live.values() if not new and usage == 0))
        peak_default = max(peak_default, sum(size for new, size, usage in live.values() if new and usage == 0))
        peak_all = max(peak_all, sum(size for new, size, _ in live.values() if new))
    return {"mountUtcSeconds": mount, "mountMethod": mount_method, "textureExtents": sorted(extents),
            "baselineDefaultPeakBytes": baseline, "viewDefaultPeakBytes": peak_default,
            "viewPeakWithStagingBytes": peak_all, "viewAllocations": additions, "unmatched": unmatched,
            "withinFixedExtentBudget": bool(baseline and additions and not unmatched and
                                             0 < peak_default <= 36 * MIB and peak_all <= 40 * MIB)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("d3d_jsonl", type=Path)
    parser.add_argument("dxg_jsonl", type=Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--mount-ms", type=int)
    parser.add_argument("--end-ms", type=int)
    args = parser.parse_args()
    result = evaluate(events(args.d3d_jsonl), list(events(args.dxg_jsonl)), (args.width, args.height),
                      args.mount_ms / 1000 if args.mount_ms is not None else None,
                      args.end_ms / 1000 if args.end_ms is not None else float("inf"))
    print(json.dumps(result, indent=2))
    raise SystemExit(not result["withinFixedExtentBudget"])
