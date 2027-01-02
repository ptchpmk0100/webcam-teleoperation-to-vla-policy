"""Recorded blocks of the delay study -> one training dataset per condition.

  python -m rll.takeover_data check BLOCK_FOLDER...                  replay every stored episode; exit 0 only if all sort the cube
  python -m rll.takeover_data build --start RUN --runs-dir runs      merge each method's two blocks after the starting demos
  python -m rll.takeover_data clean --datasets DIR --runs-dir runs   retraining sets with hand-back rescues only
  python -m rll.takeover_data label DATASET --runs-dir DIR           tasks.json for `rll.lerobot_export`, where the dataset is now

`check` puts the simulator in the stored start state, plays the stored joint targets and asks the simulator whether the cube is in
the right tray. `build` needs all 4 blocks of `rll.takeover plan`, complete and recorded by a person, and replays them first. RUN is
the folder of the scripted noisy demonstrations (`dataset/` and `tasks.json`); its right-tray episodes are taken. It writes a NEW
folder `<stamp>-delay-datasets` with `<condition>/dataset` (starting demos first, then rounds 1 and 2) and `datasets.json`.
The operator's part of a takeover is stored as an episode of its own, so the training reads it like any demonstration."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from teleop_il.dataset import (
    MANIFEST,
    DatasetError,
    DatasetWriter,
    Episode,
    read_dataset,
)

from rll.run_folder import new_run_folder
from rll.seeds import (
    DELAY_OPERATOR_SEEDS,
    NOISY_SORT_DEMO_SEEDS,
    NOISY_SORT_DEMO_SPARE_SEEDS,
)
from rll.sort_replay_check import _named_trays, _replay
from rll.sort_scene import SortEnv
from rll.takeover import (
    BLOCK_FILE,
    CONDITIONS,
    HAND_BACK_LIFT,
    SENTENCE,
    TRAY,
    extra_plan,
    plan,
    recorded_blocks,
)
from rll.task_sentences import FORMAT_VERSION, SIDECAR
from rll.tasks import handed_back, performs

DATASETS_FILE = "datasets.json"


def replays(env: SortEnv, episode: Episode) -> bool:
    return bool(_replay(env, episode, TRAY))


def check(folder: Path, env: SortEnv | None = None) -> tuple[int, list[str]]:
    """(episodes, files that do not end as recorded when replayed) of `folder/dataset`: with the cube sorted, or, for a part
    that was handed back to the policy, with the cube held at the hand-back height."""
    data, env = read_dataset(Path(folder) / "dataset"), env or SortEnv()
    if data.manifest.get("task") != "sort" or data.manifest.get("tray") != TRAY:
        raise DatasetError(f"{folder} was not recorded on the {TRAY} tray of the sorting scene")
    attempts = json.loads((Path(folder) / BLOCK_FILE).read_text())["attempts"]
    ends = [part["end"] for a in attempts if a["stored"] for part in a.get("parts") or [{"end": "sorted"}] if part.get("steps", 1)]
    bad = [entry["file"] for entry, episode, end in zip(data.manifest["episodes"], data.episodes, ends, strict=True)
           if not (replays(env, episode) or end == "handed back" and env.lift_height() >= HAND_BACK_LIFT)]
    return len(data.episodes), bad


def starting_demos(run: Path) -> list[Episode]:
    """The scripted noisy demonstrations of the study's tray, in recorded order."""
    data = read_dataset(Path(run) / "dataset")
    trays = _named_trays(Path(run) / "dataset", data.manifest["episodes"])
    episodes = [e for entry, e in zip(data.manifest["episodes"], data.episodes, strict=True) if trays.get(entry["file"]) == TRAY]
    allowed = {*NOISY_SORT_DEMO_SEEDS, *NOISY_SORT_DEMO_SPARE_SEEDS}
    if not episodes or not all(e.success and e.source == "expert" and e.seed in allowed for e in episodes):
        raise ValueError(f"{run} is not a run of successful scripted noisy demonstrations for the {TRAY} tray")
    return episodes


def _block_folders(runs_dir: Path) -> dict[int, Path]:
    extra = {b.number for b in extra_plan()}
    found = {n: folder for n, folder in recorded_blocks(runs_dir).items() if n not in extra}
    blocks = {b.number: b for b in plan()}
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
    demos = starting_demos(start)
    env, recorded = SortEnv(), {}
    for number, folder in sorted(folders.items()):
        n, bad = check(folder, env)
        if bad:
            raise ValueError(f"block {number}: {len(bad)} of {n} episodes do not replay, first {bad[0]}")
        recorded[number] = read_dataset(folder / "dataset").episodes
        if not {e.seed for e in recorded[number]} <= set(DELAY_OPERATOR_SEEDS):
            raise ValueError(f"block {number} holds seeds outside the operator's block")
    out = new_run_folder(runs_dir, "delay-datasets")
    record = {"format_version": 1, "start": str(Path(start).resolve()), "start_episodes": len(demos), "conditions": {}}
    for condition in CONDITIONS:
        blocks = [b.number for b in plan() if b.condition == condition]
        mine = [e for number in blocks for e in recorded[number]]
        writer = DatasetWriter(out / condition.name / "dataset")
        for episode in [*demos, *mine]:
            writer.add(episode)
        writer.close({"task": "sort", "tray": TRAY, "condition": condition.name})
        record["conditions"][condition.name] = {"blocks": [str(folders[number].resolve()) for number in blocks],
                                                "operator_episodes": len(mine), "operator_steps": sum(e.steps for e in mine)}
    (out / DATASETS_FILE).write_text(json.dumps(record, indent=2) + "\n")
    return out


def _handed_back_parts(folder: Path) -> list[Episode]:
    """The stored episodes of a block that ended with H, in recording order."""
    attempts = json.loads((folder / BLOCK_FILE).read_text())["attempts"]
    ends = [part["end"] for a in attempts if a["stored"] for part in a["parts"] if part.get("steps", 1)]
    episodes = read_dataset(folder / "dataset").episodes
    return [e for e, end in zip(episodes, ends, strict=True) if end == "handed back"]


def clean_handback(datasets: Path, runs_dir: Path) -> Path:
    """The retraining sets of docs/BARS.md, 2027-01-02: `takeovers` as it was; `handback` is the starting demonstrations,
    every handed-back rescue of blocks 2 and 3, and as many of block 5's first ones as it takes to keep the episode count."""
    old = json.loads((Path(datasets) / DATASETS_FILE).read_text())
    found, env = recorded_blocks(runs_dir), SortEnv()
    missing = [n for n in (2, 3, 5) if n not in found]
    if missing:
        raise ValueError(f"block {missing[0]} is not recorded yet")
    for number in (2, 3, 5):
        n, bad = check(found[number], env)
        if bad:
            raise ValueError(f"block {number}: {len(bad)} of {n} episodes do not replay, first {bad[0]}")
    demos = read_dataset(Path(datasets) / "handback-0" / "dataset").episodes[:old["start_episodes"]]
    before = old["conditions"]["handback-0"]["operator_episodes"]
    kept = _handed_back_parts(found[2]) + _handed_back_parts(found[3])
    extra = _handed_back_parts(found[5])[:before - len(kept)]
    if len(kept) + len(extra) != before:
        raise ValueError(f"block 5 has too few handed-back rescues: {before - len(kept)} are needed, {len(extra)} are there")
    out = new_run_folder(runs_dir, "delay-datasets-clean")
    shutil.copytree(Path(datasets) / "takeovers-0", out / "takeovers-0")
    writer = DatasetWriter(out / "handback-0" / "dataset")
    for episode in [*demos, *kept, *extra]:
        writer.add(episode)
    writer.close({"task": "sort", "tray": TRAY, "condition": "handback-0"})
    old["conditions"]["handback-0"] = {"blocks": [str(found[n].resolve()) for n in (2, 3, 5)], "operator_episodes": before,
                                       "operator_steps": sum(e.steps for e in [*kept, *extra])}
    old["handback_clean"] = {"from_blocks_2_and_3": len(kept), "from_block_5": len(extra)}
    (out / DATASETS_FILE).write_text(json.dumps(old, indent=2) + "\n")
    return out


def label(dataset: Path, runs_dir: Path) -> Path:
    """`tasks.json` naming the study's sentence for every episode of `dataset`. It holds the dataset's path, so it is written on
    the machine that exports."""
    dataset = Path(dataset).resolve()
    data = read_dataset(dataset)
    entries = data.manifest["episodes"]
    wrong = [m["file"] for m, e in zip(entries, data.episodes, strict=True)
             if not (performs("sort", e, SENTENCE) or handed_back(data.manifest, e))]
    if wrong:
        raise ValueError(f"{dataset}: {len(wrong)} episodes do not end in the {TRAY} tray, first {wrong[0]}")
    folder = new_run_folder(runs_dir, "delay-labels")
    (folder / SIDECAR).write_text(json.dumps({
        "format_version": FORMAT_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": "sort",
        "source": {"folder": str(dataset), "manifest_sha256": hashlib.sha256((dataset / MANIFEST).read_bytes()).hexdigest()},
        "episodes": [{"file": m["file"], "sha256": m["sha256"], "seed": m["seed"], "task": "sort", "sentence": SENTENCE}
                     for m in entries]}, indent=1) + "\n")
    return folder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rll.takeover_data", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    chk = sub.add_parser("check", help="replay the stored episodes of recorded blocks")
    chk.add_argument("blocks", type=Path, nargs="+")
    bld = sub.add_parser("build", help="one dataset per condition, from all 4 blocks")
    bld.add_argument("--start", type=Path, required=True, help="run folder of the scripted noisy sorting demonstrations")
    bld.add_argument("--runs-dir", type=Path, default=Path("runs"))
    cln = sub.add_parser("clean", help="the retraining sets with hand-back rescues only (needs block 5)")
    cln.add_argument("--datasets", type=Path, required=True)
    cln.add_argument("--runs-dir", type=Path, default=Path("runs"))
    lab = sub.add_parser("label", help="write tasks.json for a dataset of the study")
    lab.add_argument("dataset", type=Path)
    lab.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            print(f"PASS: written to {build(args.start, args.runs_dir)}")
            return 0
        if args.command == "clean":
            print(f"PASS: written to {clean_handback(args.datasets, args.runs_dir)}")
            return 0
        if args.command == "label":
            print(f"PASS: written to {label(args.dataset, args.runs_dir)}")
            return 0
        failed = 0
        for folder in args.blocks:
            n, bad = check(folder)
            failed += len(bad)
            print(f"{'FAIL' if bad else 'PASS'}: {folder}: {n - len(bad)} of {n} stored episodes sort the cube when replayed"
                  + (f"; not {', '.join(bad)}" if bad else ""))
        return 1 if failed else 0
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"FAIL: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
