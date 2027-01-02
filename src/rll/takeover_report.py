"""Read the delay study against its bars (docs/BARS.md, the section on the delay study).

  python -m rll.takeover_report pilot PILOT_FOLDER... --start-score RESULT_JSON     the four gates before the main recording
  python -m rll.takeover_report work --runs-dir runs                                the operator's work per rescue, from the 4 blocks
  python -m rll.takeover_report learning SCORES_DIR                                 success after retraining, from 10 scored runs

Work of a method is the driving plus waiting time of ALL its rescue attempts in its two blocks, divided by the rescues that ended
sorted, so a failed rescue counts. An attempt the end of a block cut off does not count. The bar: `handback` needs at least 20% less than
`takeovers`, and the 95% interval (resampling rescue attempts) of the ratio stays below 1.

`learning` reads SCORES_DIR/<method>-0-seed<0..4>/result.json. The bar: `handback` is not worse, meaning both 95% intervals of
(handback - takeovers) lie above -10 points: a t interval over training runs and one from resampling the 200 test layouts. Neither
covers the operator: one person recorded once, so nothing here says how another person would do."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from rll.policy_harness import HarnessError
from rll.sort_harness import CAMERAS, SEED_BLOCKS, check_result
from rll.takeover import (
    BLOCK_FILE,
    CONDITIONS,
    MAX_STEPS,
    PILOT_ATTEMPTS,
    RECHECK_DELAYS,
    TRAY,
    extra_plan,
    plan,
    recorded_blocks,
)

TRAINING_SEEDS = tuple(range(5))
WORK_BAR = 0.8                               # handback's work over takeovers' work, at most
LOSS_BAR = 10.0                              # points
T_975_DF8 = 2.3060                           # 2 methods x (5 - 1) runs
RESAMPLES = 10_000
STEP_SECONDS = 0.05


class ReportError(ValueError):
    pass


# ---- pilot ---------------------------------------------------------------------------------------------------------------

def _pilot_cells(folders) -> dict[str, dict]:
    cells = {}
    for folder in folders:
        try:
            data = json.loads((Path(folder) / BLOCK_FILE).read_text())
            name, attempts = data["condition"], data["attempts"]
            bad = data["block"] is not None or data["source"] != "human" or not data["complete"] or len(attempts) != PILOT_ATTEMPTS
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ReportError(f"{folder}: {type(error).__name__}: {error}") from error
        number = data.get("recheck")
        if number is not None:
            if number not in range(1, len(RECHECK_DELAYS) + 1) or name != f"demos-{RECHECK_DELAYS[number - 1]}":
                bad = True
            name = f"recheck-{number}"
        if bad or name in cells:
            raise ReportError(f"{folder}: a pilot cell is one complete webcam recording of {PILOT_ATTEMPTS} pilot attempts, once per condition")
        cells[name] = data
    missing = [n for n in ("demos-0", "demos-400", "takeovers-0") if n not in cells]
    if missing:
        raise ReportError(f"no pilot recording of {', '.join(missing)}")
    sets = [f"recheck-{n}" for n in range(1, len(RECHECK_DELAYS) + 1)]
    if any(n in cells for n in sets) and not all(n in cells for n in sets):
        raise ReportError(f"the second reading of gate 2 needs all of {', '.join(sets)}")
    return cells


def pilot_gates(cells: dict[str, dict], start_successes: int, start_n: int) -> list[tuple[bool, str]]:
    def sorted_seconds(*names):
        return [a["steps"] * STEP_SECONDS for name in names for a in cells[name]["attempts"] if a["outcome"] == "sorted"]

    direct, late = sorted_seconds("demos-0"), sorted_seconds("demos-400")
    first = direct
    lost_needed, label = 3, "400 ms against 0 ms"
    if "recheck-1" in cells:                                     # the second reading replaces the first for gate 2 only
        by_delay = {d: [f"recheck-{n}" for n, x in enumerate(RECHECK_DELAYS, start=1) if x == d] for d in (0, 400)}
        direct, late = sorted_seconds(*by_delay[0]), sorted_seconds(*by_delay[400])
        lost_needed, label = 6, "400 ms against 0 ms, second reading of 20 attempts each"
    slower = float(np.median(late) / np.median(direct) - 1) if direct and late else math.nan
    fewer = len(direct) - len(late)
    runs = cells["takeovers-0"]["attempts"]
    alone = sum(a["outcome"] == "policy alone" for a in runs)
    rescued = len(sorted_seconds("takeovers-0"))
    failing = len(runs) - alone
    score = 100 * start_successes / start_n
    return [
        (len(first) >= 4, f"webcam sorting at 0 ms: {len(first)} of 10 (at least 4)"),
        (slower >= 0.25 or fewer >= lost_needed,
         f"{label}: median time {100 * slower:+.0f}% (at least +25%), {fewer} fewer sorted (or at least {lost_needed})"),
        (2 * rescued >= failing, (f"takeovers at 0 ms: {rescued} of {failing} runs the policy did not finish were sorted "
                                     f"(at least half); the policy finished {alone} alone")),
        (30 <= score <= 70, f"starting policy at {MAX_STEPS} steps: {start_successes}/{start_n} (30 to 70 of 100)")]


# ---- main ----------------------------------------------------------------------------------------------------------------

def read_score(path: Path, block: str = "delay-dev") -> np.ndarray:
    """One policy's success per test layout, from a passed `rll.sort_harness` result on the study's tray."""
    try:
        data = json.loads(Path(path).read_text())
        check_result(data, SEED_BLOCKS, MAX_STEPS)
        (row,) = data["trays"]
        if data["seed_block"] != block or row["tray"] != TRAY or set((data["camera_map"] or {}).values()) != set(CAMERAS):
            raise ReportError(f"{path} is not a score of a two-camera policy on the {TRAY} tray and the {block} seeds")
        return np.array([e["success"] for e in row["episodes"]])
    except (HarnessError, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        if isinstance(error, ReportError):
            raise
        raise ReportError(f"{path}: {type(error).__name__}: {error}") from error


def read_scores(folder: Path) -> dict[str, np.ndarray]:
    """Condition name -> (training seeds, layouts) of success."""
    return {c.name: np.stack([read_score(Path(folder) / f"{c.name}-seed{s}" / "result.json") for s in TRAINING_SEEDS])
            for c in CONDITIONS}


def work_of(attempts: list[dict], resample_seed: int = 0) -> dict:
    """The work bar from the attempts of all blocks, each with its `method`."""
    rows = {}
    for method in ("takeovers", "handback"):
        mine = [a for a in attempts if a["method"] == method and a["parts"] and a["outcome"] != "cut off"]
        seconds = np.array([a["seconds"]["driving"] + a["seconds"]["waiting"] for a in mine])
        sorted_ = np.array([a["outcome"] == "sorted" for a in mine])
        if not sorted_.any():
            raise ReportError(f"no sorted rescue in the {method} blocks")
        rows[method] = (seconds, sorted_)
    rng = np.random.default_rng(resample_seed)

    def resampled(method):
        seconds, sorted_ = rows[method]
        i = rng.integers(0, len(seconds), (RESAMPLES, len(seconds)))
        return seconds[i].sum(axis=1) / np.maximum(sorted_[i].sum(axis=1), 1)

    per = {m: float(s.sum() / ok.sum()) for m, (s, ok) in rows.items()}
    low, high = (float(v) for v in np.percentile(resampled("handback") / resampled("takeovers"), [2.5, 97.5]))
    ratio = per["handback"] / per["takeovers"]
    return {"seconds_per_sorted_rescue": per, "rescues": {m: len(s) for m, (s, _) in rows.items()},
            "sorted": {m: int(ok.sum()) for m, (_, ok) in rows.items()}, "ratio": ratio, "interval": (low, high),
            "met": bool(ratio <= WORK_BAR and high < 1)}


def work_report(runs_dir: Path) -> str:
    found = recorded_blocks(runs_dir)
    missing = [b.number for b in plan() if b.number not in found]
    if missing:
        raise ReportError(f"block {missing[0]} is not recorded yet")
    lines = _work_lines(found, plan())
    if all(b.number in found for b in extra_plan()):
        lines += ["", "extra pair (blocks 5 and 6), on its own:", *_work_lines(found, extra_plan())]
    return "\n".join(lines)


def _work_lines(found: dict[int, Path], blocks) -> list[str]:
    attempts = []
    for block in blocks:
        data = json.loads((found[block.number] / BLOCK_FILE).read_text())
        attempts += [{**a, "method": data["method"]} for a in data["attempts"]]
    r = work_of(attempts)
    rescued = [a for a in attempts if a["method"] == "handback" and a["parts"] and a["outcome"] != "cut off"]
    handed = sum(any(part.get("end") == "handed back" for part in a["parts"]) for a in rescued)
    lines = [f"{m:10s} {r['sorted'][m]} of {r['rescues'][m]} rescues sorted, {r['seconds_per_sorted_rescue'][m]:.1f} s of work per sorted rescue"
             for m in ("takeovers", "handback")]
    lines += [f"handback needs {100 * (1 - r['ratio']):.0f}% less work (ratio {r['ratio']:.2f}, 95% {r['interval'][0]:.2f} to {r['interval'][1]:.2f})",
              f"BAR {'MET' if r['met'] else 'NOT MET'}: at least 20% less, the interval below 1",
              f"H was pressed in {handed} of {len(rescued)} handback rescues"]
    return lines


def learning_report(scores: dict[str, np.ndarray], resample_seed: int = 0) -> tuple[str, dict]:
    lines = [f"{'method':12s} mean of {len(TRAINING_SEEDS)} runs   each run"]
    runs = {c.method: 100 * scores[c.name].mean(axis=1) for c in CONDITIONS}
    for method, values in runs.items():
        lines.append(f"{method:12s} {values.mean():5.1f}            {'  '.join(f'{v:.1f}' for v in values)}")
    gap = float(runs["handback"].mean() - runs["takeovers"].mean())
    half = T_975_DF8 * math.sqrt(sum(v.var(ddof=1) for v in runs.values()) / len(TRAINING_SEEDS))
    names = {c.method: c.name for c in CONDITIONS}
    per_layout = 100 * (scores[names["handback"]].mean(axis=0) - scores[names["takeovers"]].mean(axis=0))
    rng = np.random.default_rng(resample_seed)
    means = per_layout[rng.integers(0, len(per_layout), (RESAMPLES, len(per_layout)))].mean(axis=1)
    by_run, by_layout = (gap - half, gap + half), tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))
    r = {"gap": gap, "over_training_runs": by_run, "over_layouts": by_layout,
         "met": bool(min(by_run[0], by_layout[0]) > -LOSS_BAR)}
    lines += [f"handback minus takeovers: {gap:+.1f} points",
              "  95% over training runs {:+.1f} to {:+.1f}".format(*by_run),
              "  95% over test layouts  {:+.1f} to {:+.1f}".format(*by_layout),
              f"BAR {'MET' if r['met'] else 'NOT MET'}: not worse, both intervals above -{LOSS_BAR:.0f} points"]
    return "\n".join(lines), r


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.takeover_report", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pilot = sub.add_parser("pilot")
    pilot.add_argument("folders", type=Path, nargs="+")
    pilot.add_argument("--start-score", type=Path, required=True, help="result.json of the starting policy at 800 steps")
    work = sub.add_parser("work")
    work.add_argument("--runs-dir", type=Path, default=Path("runs"))
    learning = sub.add_parser("learning")
    learning.add_argument("scores", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "work":
            print(work_report(args.runs_dir))
            return 0
        if args.command == "learning":
            print(learning_report(read_scores(args.scores))[0])
            return 0
        start = read_score(args.start_score, "dev")
        gates = pilot_gates(_pilot_cells(args.folders), int(start.sum()), len(start))
    except (ReportError, KeyError, OSError, ValueError) as error:
        print(f"FAIL: {error}")
        return 1
    for ok, text in gates:
        print(f"{'pass' if ok else 'FAIL'}  {text}")
    passed = all(ok for ok, _ in gates)
    print("PILOT PASSED: the main recording can start" if passed else "PILOT NOT PASSED: do not start the main recording")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
