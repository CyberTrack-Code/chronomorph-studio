import json
from pathlib import Path
from runpy import run_path


evaluate = run_path(str(Path(__file__).parents[1] / "scripts" / "qualify-v2-pairs.py"))["evaluate"]


def receipt(signal=.006, scenario_result=.005):
    rows = ["Native v2 pair fixture subtropical-high-uv 420 660 1000 -1000 exposure=750"]

    def render(trial, scenario, baseline):
        mode = "scenario" if scenario else "neutral"
        rows.extend((
            f"Native v2 pair trial {trial} {mode}",
            f"trace paired_settled={baseline}",
            "trace paired_appearance=" + json.dumps({"target": [0, 0, signal if scenario else 0, 0],
                                                      "hd": [0, 0, scenario_result if scenario else 0, 0]}),
            "trace vram=" + json.dumps(dict(adapter="same", baselineMiB=baseline, peakMiB=9000,
                admissionHeadroomMiB=1024, minimumHeadroomMiB=1024,
                torchFinalAllocatedBytes=0, torchFinalReservedBytes=0)),
            'trace torch_exit={"torchFinalAllocatedBytes":0,"torchFinalReservedBytes":0}',
            f'Native v2 pair result {trial} "Generated HD illustration"',
        ))

    render(0, False, 4000)
    for pair, baselines in ((1, [(4000, 4020), (4000, 4016)]), (2, [(4000, 4000)]), (3, [(4000, 4000)])):
        for attempt, (a, b) in enumerate(baselines, 1):
            rows.append(f"Native v2 pair attempt {pair} {attempt}")
            render(2 * pair - 1, pair == 2, a)
            render(2 * pair, pair != 2, b)
            rows.append(f"Native v2 pair baseline {pair} {attempt} {a} {b}")
    return rows


def test_full_signal_qualification_retains_an_invalid_attempt_and_passes_its_recapture():
    result = evaluate(receipt())
    assert result["failures"] == []
    assert len(result["trials"]) == 9
    assert [pair["attempts"] for pair in result["pairs"]] == [2, 1, 1]
    assert result["pairs"][0]["baselineDeltaMiB"] == 16


def test_full_signal_qualification_rejects_low_signal_wrong_direction_and_unretained_attempts():
    assert any("directional band" in error for error in evaluate(receipt(signal=.003))["failures"])
    assert any("direction" in error for error in evaluate(receipt(scenario_result=-.005))["failures"])
    rows = receipt()
    del rows[rows.index("Native v2 pair baseline 1 1 4000 4020")]
    assert evaluate(rows)["failures"]
