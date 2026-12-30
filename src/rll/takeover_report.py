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

from rll.policy_harness import HarnessError
from rll.sort_harness import CAMERAS, SEED_BLOCKS, check_result
from rll.takeover import (
    BLOCK_FILE,
    CONDITIONS,
    MAX_STEPS,
    PILOT_ATTEMPTS,
    RECHECK_DELAYS,
    TRAY,
    Condition,
)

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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.takeover_report", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pilot = sub.add_parser("pilot")
    pilot.add_argument("folders", type=Path, nargs="+")
    pilot.add_argument("--start-score", type=Path, required=True, help="result.json of the starting policy at 800 steps")
    final = sub.add_parser("main")
    final.add_argument("scores", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "main":
            print(main_report(read_scores(args.scores))[0])
            return 0
        start = read_score(args.start_score, "dev")
        gates = pilot_gates(_pilot_cells(args.folders), int(start.sum()), len(start))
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
