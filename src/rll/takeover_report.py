"""Read the delay study against its bars (docs/BARS.md, the section on the delay study).

  python -m rll.takeover_report pilot PILOT_FOLDER... --start-score RESULT_JSON     the four gates before the main recording
  python -m rll.takeover_report main SCORES_DIR                                     the main question, from 30 scored runs

`main` reads SCORES_DIR/<condition>-seed<0..4>/result.json. The number asked for is the change of the gap between the methods from 0 to
400 ms, in points of success: (takeovers - demos at 400 ms) - (takeovers - demos at 0 ms). Two 95% intervals are printed and BOTH must
exclude zero: a t interval over training runs (pooled spread within the four conditions), and one from resampling the 200 test
layouts. Neither covers the operator: the recordings exist once, from one person, so nothing here says how another person would do."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from rll.seeds import DELAY_DEV_SEEDS
from rll.takeover import BLOCK_FILE, CONDITIONS, MAX_STEPS, PILOT_ATTEMPTS, Condition

TRAINING_SEEDS = tuple(range(5))
CHANGE_BAR = 20.0                            # points
T_975_DF16 = 2.1199                          # 4 conditions x (5 - 1) runs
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
        if bad or name in cells:
            raise ReportError(f"{folder}: a pilot cell is one complete webcam recording of {PILOT_ATTEMPTS} pilot attempts, once per condition")
        cells[name] = data
    missing = [n for n in ("demos-0", "demos-400", "takeovers-0") if n not in cells]
    if missing:
        raise ReportError(f"no pilot recording of {', '.join(missing)}")
    return cells


def pilot_gates(cells: dict[str, dict], start_successes: int, start_n: int) -> list[tuple[bool, str]]:
    def placed(name):
        return [a["steps"] * STEP_SECONDS for a in cells[name]["attempts"] if a["outcome"] == "placed"]

    direct, late = placed("demos-0"), placed("demos-400")
    slower = float(np.median(late) / np.median(direct) - 1) if direct and late else math.nan
    fewer = len(direct) - len(late)
    runs = cells["takeovers-0"]["attempts"]
    alone = sum(a["outcome"] == "policy alone" for a in runs)
    rescued = len(placed("takeovers-0"))
    failing = len(runs) - alone
    score = 100 * start_successes / start_n
    return [
        (len(direct) >= 6, f"webcam placing at 0 ms: {len(direct)} of 10 (at least 6)"),
        (slower >= 0.25 or fewer >= 3, f"400 ms against 0 ms: median time {100 * slower:+.0f}% (at least +25%), {fewer} fewer placed (or at least 3)"),
        (rescued >= min(5, failing), (f"takeovers at 0 ms: {rescued} of {failing} runs the policy did not finish were placed "
                                     f"(at least 5, or all if fewer); the policy finished {alone} alone")),
        (30 <= score <= 70, f"starting policy at {MAX_STEPS} steps: {start_successes}/{start_n} (30 to 70 of 100)")]


# ---- main ----------------------------------------------------------------------------------------------------------------

def read_score(path: Path, seeds=DELAY_DEV_SEEDS) -> np.ndarray:
    """One run's success per test layout, from a `rll.policy_harness` result."""
    try:
        data = json.loads(Path(path).read_text())
        cells, failed = data["cells"], set(data["cells"][0]["failed_seeds"])
        ok = (data["passed"] is True and data["seed_block"] == "delay-dev" and data["max_steps"] == MAX_STEPS and len(cells) == 1
              and cells[0]["task"] == "place" and cells[0]["n"] == len(seeds) and failed <= set(seeds)
              and cells[0]["successes"] == len(seeds) - len(failed))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise ReportError(f"{path}: {type(error).__name__}: {error}") from error
    if not ok:
        raise ReportError(f"{path} is not a passed score of one placing policy on the {len(seeds)} delay-dev seeds at {MAX_STEPS} steps")
    return np.array([seed not in failed for seed in seeds])


def read_scores(folder: Path) -> dict[str, np.ndarray]:
    """Condition name -> (training seeds, layouts) of success."""
    return {c.name: np.stack([read_score(Path(folder) / f"{c.name}-seed{s}" / "result.json") for s in TRAINING_SEEDS])
            for c in CONDITIONS}


def change_of_gap(scores: dict[str, np.ndarray], resample_seed: int = 0) -> dict:
    """The change of (takeovers - demos) from 0 to 400 ms, in points, with both intervals."""
    signs = {"takeovers-400": 1, "demos-400": -1, "takeovers-0": -1, "demos-0": 1}
    runs = {name: 100 * scores[name].mean(axis=1) for name in signs}
    change = float(sum(sign * runs[name].mean() for name, sign in signs.items()))
    k = len(TRAINING_SEEDS)
    pooled = float(np.mean([runs[name].var(ddof=1) for name in signs]))
    half = T_975_DF16 * math.sqrt(4 * pooled / k)
    per_layout = 100 * sum(sign * scores[name].mean(axis=0) for name, sign in signs.items())
    rng = np.random.default_rng(resample_seed)
    means = per_layout[rng.integers(0, len(per_layout), (RESAMPLES, len(per_layout)))].mean(axis=1)
    by_run, by_layout = (change - half, change + half), tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))
    clear = all(low > 0 or high < 0 for low, high in (by_run, by_layout))
    return {"change": change, "over_training_runs": by_run, "over_layouts": by_layout,
            "met": bool(abs(change) >= CHANGE_BAR and clear)}


def main_report(scores: dict[str, np.ndarray]) -> tuple[str, dict]:
    lines = [f"{'condition':15s} mean of {len(TRAINING_SEEDS)} runs   each run"]
    for c in CONDITIONS:
        runs = 100 * scores[c.name].mean(axis=1)
        lines.append(f"{c.name:15s} {runs.mean():5.1f}            {'  '.join(f'{r:.1f}' for r in runs)}")
    for ms in sorted({c.delay_ms for c in CONDITIONS}):
        gap = 100 * (scores[Condition('takeovers', ms).name].mean() - scores[Condition('demos', ms).name].mean())
        lines.append(f"takeovers minus demos at {ms} ms: {gap:+.1f} points{' (descriptive only)' if ms == 200 else ''}")
    r = change_of_gap(scores)
    lines += [f"change of the gap, 0 to 400 ms: {r['change']:+.1f} points",
              "  95% over training runs {:+.1f} to {:+.1f}".format(*r["over_training_runs"]),
              "  95% over test layouts  {:+.1f} to {:+.1f}".format(*r["over_layouts"]),
              f"BAR {'MET' if r['met'] else 'NOT MET'}: at least {CHANGE_BAR:.0f} points either way, both intervals without zero"]
    return "\n".join(lines), r


def _start_score(path: Path) -> tuple[int, int]:
    try:
        data = json.loads(path.read_text())
        cell = data["cells"][0]
        if data["max_steps"] != MAX_STEPS or cell["task"] != "place" or not data["passed"] or data.get("diagnosis"):
            raise ReportError(f"{path} is not a passed placing score at {MAX_STEPS} steps")
        return int(cell["successes"]), int(cell["n"])
    except (OSError, KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise ReportError(f"{path}: {type(error).__name__}: {error}") from error


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.takeover_report", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pilot = sub.add_parser("pilot")
    pilot.add_argument("folders", type=Path, nargs="+")
    pilot.add_argument("--start-score", type=Path, required=True, help="result.json of the starting policy at 600 steps")
    final = sub.add_parser("main")
    final.add_argument("scores", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "main":
            print(main_report(read_scores(args.scores))[0])
            return 0
        gates = pilot_gates(_pilot_cells(args.folders), *_start_score(args.start_score))
    except ReportError as error:
        print(f"FAIL: {error}")
        return 1
    for ok, text in gates:
        print(f"{'pass' if ok else 'FAIL'}  {text}")
    passed = all(ok for ok, _ in gates)
    print("PILOT PASSED: the main recording can start" if passed else "PILOT NOT PASSED: do not start the main recording")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
