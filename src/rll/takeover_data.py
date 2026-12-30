"""Recorded blocks of the delay study -> one training dataset per condition.

  python -m rll.takeover_data check BLOCK_FOLDER...                replay every stored episode; exit 0 only if all place the cube
  python -m rll.takeover_data build --start DATASET --runs-dir runs   merge each condition's three blocks after the starting demos

`check` puts the simulator in the stored start state, plays the stored joint targets and asks the simulator whether the cube is
placed. `build` needs all 18 blocks of `rll.takeover plan`, complete and recorded by a person, and replays them first. It writes a
NEW folder `<stamp>-delay-datasets` with `<condition>/dataset` (starting demos first, then rounds 1 to 3) and `datasets.json`.
The operator's part of a takeover is stored as an episode of its own, so the training reads it like any demonstration."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from teleop_il.dataset import DatasetError, merge_datasets, read_dataset

from rll.place import PlaceEnv
from rll.run_folder import new_run_folder
from rll.seeds import DELAY_OPERATOR_SEEDS, PLACE_DEMO_SEEDS
from rll.takeover import BLOCK_FILE, CONDITIONS, plan, recorded_blocks

DATASETS_FILE = "datasets.json"


def replays(env: PlaceEnv, episode) -> bool:
    env.restore(episode.initial_state)
    for action in episode.joint_targets:
        env.step(action)
    return bool(env.success())


def check(folder: Path, env: PlaceEnv | None = None) -> tuple[int, list[str]]:
    """(episodes, files that do not place the cube when replayed) of `folder/dataset`."""
    data, env = read_dataset(Path(folder) / "dataset"), env or PlaceEnv()
    bad = []
    for entry, episode in zip(data.manifest["episodes"], data.episodes, strict=True):
        if "target" not in episode.initial_state:
            raise DatasetError(f"{entry['file']}: the start state has no target, so this is not a placing episode")
        if not replays(env, episode):
            bad.append(entry["file"])
    return len(data.episodes), bad


def _block_folders(runs_dir: Path) -> dict[int, Path]:
    found, blocks = recorded_blocks(runs_dir), {b.number: b for b in plan()}
    missing = [n for n in blocks if n not in found]
    if missing:
        raise ValueError(f"{len(missing)} of {len(blocks)} blocks are not recorded yet, first block {missing[0]}")
    for number, folder in found.items():
        data = json.loads((folder / BLOCK_FILE).read_text())
        block = blocks.get(number)
        if block is None or data["condition"] != block.condition.name or data["round"] != block.round:
            raise ValueError(f"{folder} does not match block {number} of the plan")
    return found


def build(start: Path, runs_dir: Path) -> Path:
    folders = _block_folders(runs_dir)
    demos = read_dataset(start)
    seeds = {e.seed for e in demos.episodes}
    if not demos.episodes or not all(e.success for e in demos.episodes) or not seeds <= set(PLACE_DEMO_SEEDS):
        raise ValueError(f"{start} is not a set of successful scripted placing demonstrations")
    env, counts = PlaceEnv(), {}
    for number, folder in sorted(folders.items()):
        n, bad = check(folder, env)
        if bad:
            raise ValueError(f"block {number}: {len(bad)} of {n} episodes do not replay, first {bad[0]}")
        if not {e.seed for e in read_dataset(folder / "dataset").episodes} <= set(DELAY_OPERATOR_SEEDS):
            raise ValueError(f"block {number} holds seeds outside the operator's block")
        counts[number] = n
    out = new_run_folder(runs_dir, "delay-datasets")
    record = {"format_version": 1, "start": str(Path(start).resolve()), "start_episodes": len(demos.episodes), "conditions": {}}
    for condition in CONDITIONS:
        blocks = [b for b in plan() if b.condition == condition]
        merge_datasets([start, *(folders[b.number] / "dataset" for b in blocks)], out / condition.name / "dataset")
        record["conditions"][condition.name] = {
            "blocks": [str(folders[b.number].resolve()) for b in blocks], "operator_episodes": sum(counts[b.number] for b in blocks)}
    (out / DATASETS_FILE).write_text(json.dumps(record, indent=2) + "\n")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.takeover_data", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    chk = sub.add_parser("check", help="replay the stored episodes of recorded blocks")
    chk.add_argument("blocks", type=Path, nargs="+")
    bld = sub.add_parser("build", help="one dataset per condition, from all 18 blocks")
    bld.add_argument("--start", type=Path, required=True, help="the 100 scripted placing demonstrations (a dataset folder)")
    bld.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            print(f"PASS: written to {build(args.start, args.runs_dir)}")
            return 0
        failed = 0
        for folder in args.blocks:
            n, bad = check(folder)
            failed += len(bad)
            print(f"{'FAIL' if bad else 'PASS'}: {folder}: {n - len(bad)} of {n} stored episodes place the cube when replayed"
                  + (f"; not {', '.join(bad)}" if bad else ""))
        return 1 if failed else 0
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"FAIL: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
