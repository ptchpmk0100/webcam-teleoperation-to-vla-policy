"""Train and score the delay study's policies on Kaggle, so the operator's computer only records.

  bundle   on the computer: a zip with the code, the simulator model and either the starting checkpoint (pilot) or the two
           method datasets of `rll.takeover_data build` (main study)
  start    on Kaggle: score the starting checkpoint at 800 steps on the development seeds (a pilot gate)
  run      on Kaggle: for every condition and training seed, train ACT and score it on the 200 delay-study seeds

`run` renders the images itself, uses every GPU of the session, starts no job that would not finish before `--hours`, and skips jobs whose
`result.json` is in a `--done` folder (the output of an earlier session). This file needs only the standard library.
Two Python environments: the one running this file has LeRobot (numpy < 2.3); `--sim-python` has this repository (numpy 2.5)."""
from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("takeovers-0", "handback-0")
TRAINING_SEEDS = tuple(range(5))
STEPS, BATCH_SIZE, MAX_STEPS = 20_000, 8, 800      # 800 control steps is 40 s
TASK = "sort-right"
CODE = ("src", "tools", "pyproject.toml", "uv.lock", "LICENSE", "README.md", "vendor/teleop-il/src",
        "vendor/teleop-il/pyproject.toml", "vendor/teleop-il/README.md", "vendor/teleop-il/assets/mujoco_menagerie/robotstudio_so101")
SKIP = {"__pycache__", ".venv", ".git"}


class Bad(Exception):
    pass


class FailParser(argparse.ArgumentParser):
    def error(self, message):
        raise Bad(message)


def _files(folder: Path):
    if folder.is_file():
        yield folder
        return
    for path in sorted(folder.rglob("*")):
        if path.is_file() and not SKIP & set(path.relative_to(folder).parts):
            yield path


def bundle(out: Path, checkpoint: Path | None, datasets: Path | None, root: Path = ROOT) -> None:
    if (checkpoint is None) == (datasets is None):
        raise Bad("give either --checkpoint (pilot) or --datasets (main study)")
    if out.exists():
        raise Bad(f"{out} already exists; bundles are never overwritten")
    missing = [name for name in CODE if not (root / name).exists()]
    if missing:
        raise Bad(f"{root / missing[0]} is missing (run vendor/teleop-il/scripts/fetch_assets.sh for the simulator model)")
    extra = []
    if checkpoint is not None:
        if not (checkpoint / "config.json").is_file() or not (checkpoint / "model.safetensors").is_file():
            raise Bad(f"{checkpoint} is not a LeRobot pretrained_model folder")
        extra = [(checkpoint, "start_checkpoint")]
    else:
        absent = [c for c in CONDITIONS if not (datasets / c / "dataset" / "manifest.json").is_file()]
        if absent or not (datasets / "datasets.json").is_file():
            raise Bad(f"{datasets} is not a complete output of rll.takeover_data build" + (f" (no {absent[0]})" if absent else ""))
        extra = [(datasets, "conditions")]
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for source, name in [*((root / n, n) for n in CODE), *extra]:
            for path in _files(source):
                archive.write(path, name if source.is_file() else f"{name}/{path.relative_to(source).as_posix()}")
        archive.writestr("delay_bundle.json", json.dumps({"kind": "pilot" if checkpoint else "main"}) + "\n")
    print(f"BUNDLE: {out} ({out.stat().st_size / 1e6:.0f} MB)")


def _call(command: list[str], log: Path, **env) -> None:
    """Run in the repository with its output in `log`; a failure ends in one line with the log's tail."""
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | env
    with open(log, "a", encoding="utf-8") as stream:
        code = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=environment, check=False).returncode
    if code != 0:
        tail = " | ".join(log.read_text(errors="replace").strip().splitlines()[-5:])[-800:]
        raise Bad(f"exit {code} from {shlex.join(command[:6])} ...: {tail}")


def _only(folder: Path, pattern: str) -> Path:
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise Bad(f"expected one {pattern} in {folder}, found {len(found)}")
    return found[0]


def prepare(condition: str, work: Path, sim: str) -> Path:
    """Render, label and export one condition; the LeRobot dataset folder. Reused if it is already there."""
    folder = work / "exports" / condition
    if folder.is_dir():
        ready = sorted(folder.glob("*-lerobot-export/run.json"))
        if ready:
            return ready[0].parent / "dataset"
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    source, log = ROOT / "conditions" / condition / "dataset", folder / "log.txt"
    _call([sim, "-m", "rll.takeover_data", "label", str(source), "--runs-dir", str(folder)], log)
    tasks = _only(folder, "*-delay-labels") / "tasks.json"
    _call([sim, "-m", "rll.lerobot_export", "export", str(source), str(tasks), "--runs-dir", str(folder)], log)
    return _only(folder, "*-lerobot-export") / "dataset"


def score(checkpoint: Path, seeds: str, out: Path, sim: str, device: str, max_steps: int = MAX_STEPS) -> dict:
    server = shlex.join([sys.executable, str(ROOT / "tools" / "lerobot_policy_server.py"), "--checkpoint", str(checkpoint), "--device", device, "--cameras", "front,wrist"])
    config = checkpoint / "config.json"
    every = json.loads(config.read_text()).get("n_action_steps", 1) if config.is_file() else 1      # pictures it reads
    _call([sim, "-m", "rll.sort_harness", "score", "--policy", f"pipe:{server}", "--tray", "right", "--seeds", seeds,
           "--max-steps", str(max_steps), "--runs-dir", str(out / "score")], out / "score.log", RLL_RENDER_EVERY=str(every))
    return json.loads((_only(out / "score", "*-sort-harness") / "result.json").read_text())


def one(condition: str, seed: int, data: Path, out: Path, sim: str, *, device: str = "cuda", steps: int = STEPS,
        batch_size: int = BATCH_SIZE, seeds: str = "delay-dev", max_steps: int = MAX_STEPS, trained: Path | None = None) -> None:
    """Train one policy and score it. `result.json` is written last, so its presence means the job is finished."""
    sys.path.insert(0, str(ROOT / "tools"))
    import colab_train

    started = time.time()
    folder = out / f"{condition}-seed{seed}"
    if folder.exists():
        raise Bad(f"{folder} already exists; results are never overwritten")
    folder.mkdir(parents=True)
    episodes = json.loads((data / "meta" / "info.json").read_text())["total_episodes"]
    last = folder / f"{TASK}_act_{episodes}-train" / "checkpoints" / f"{steps:06d}"
    if trained is not None:                                               # a policy an earlier session trained: score it only
        shutil.copytree(trained, last / "pretrained_model")
    elif colab_train.run_training(TASK, episodes, data, folder, steps=steps, batch_size=batch_size, seed=seed) != 0:
        raise Bad(f"training {folder.name} failed; see {folder / f'{TASK}_act_{episodes}.log'}")
    shutil.rmtree(last / "training_state", ignore_errors=True)            # optimizer state: two thirds of the disk space
    result = score(last / "pretrained_model", seeds, folder, sim, device, max_steps)
    result["delay_study"] = {"condition": condition, "training_seed": seed, "episodes": episodes, "steps": steps, "batch_size": batch_size,
                             "renderer": os.environ.get("MUJOCO_GL"), "seconds": time.time() - started}
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    cell = result["trays"][0]
    print(f"RESULT {folder.name}: {cell['successes']}/{cell['n']} sorted, {episodes} episodes, {(time.time() - started) / 60:.0f} min", flush=True)


def jobs(done: list[Path]) -> list[tuple[str, int]]:
    """Unfinished (condition, seed) pairs, one training seed of every condition before the next seed."""
    finished = {path.parent.name for folder in done if folder.is_dir() for path in folder.rglob("result.json")}
    return [(c, s) for s in TRAINING_SEEDS for c in CONDITIONS if f"{c}-seed{s}" not in finished]


def trained_before(done: list[Path], job: str, steps: int = STEPS) -> Path | None:
    """The finished checkpoint of `job` in an earlier session's output, if there is one."""
    for folder in done:
        for path in folder.rglob(f"{job}/*-train/checkpoints/{steps:06d}/pretrained_model"):
            if (path / "model.safetensors").is_file():
                return path
    return None


def draw(work: Path, sim: str, only: list[str] | None = None) -> int:
    """Draw and export the datasets without training, for a session without a GPU."""
    for condition in only or CONDITIONS:
        print(f"drawing {condition}", flush=True)
        print(f"DRAWN: {prepare(condition, work, sim)}", flush=True)
    return 0


def run(out: Path, work: Path, sim: str, done: list[Path], gpus: int, hours: float, first_job_hours: float,
        only: list[str] | None = None) -> int:
    began, todo = time.time(), [job for job in jobs([*done, out]) if not only or job[0] in only]
    if not todo:
        print("nothing left to do: all runs are scored")
        return 0
    print(f"{len(todo)} of {len(CONDITIONS) * len(TRAINING_SEEDS)} runs left", flush=True)
    # Rendering a condition takes long, so a run starts as soon as its own images are there and the rest follow meanwhile.
    pool = ThreadPoolExecutor(3)
    data = {c: pool.submit(prepare, c, work, sim) for c in dict.fromkeys(condition for condition, _ in todo)}
    waiting, timed, failures = queue.SimpleQueue(), [], []            # list.append is safe between threads
    for job in todo:
        waiting.put(job)

    def worker(gpu: int) -> None:
        while not failures:
            if time.time() - began + 1.15 * max(timed, default=first_job_hours * 3600) > hours * 3600:
                return
            try:
                condition, seed = waiting.get_nowait()
            except queue.Empty:
                return
            try:
                folder = data[condition].result()
            except Exception as problem:  # noqa: BLE001  a thread must report its failure, not die with it
                print(f"FAIL: images of {condition}: {problem}", flush=True)
                failures.append(f"{condition}-seed{seed}")
                return
            started = time.time()
            command = [sys.executable, str(Path(__file__).resolve()), "one", "--condition", condition, "--seed", str(seed),
                       "--data", str(folder), "--out", str(out), "--sim-python", sim]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            earlier = trained_before(done, f"{condition}-seed{seed}")
            if earlier is not None:
                command += ["--trained", str(earlier)]
            code = subprocess.run(command, env=env, check=False).returncode
            if code != 0:
                failures.append(f"{condition}-seed{seed}")
            elif earlier is None:                                      # scoring alone says nothing about a job's length
                timed.append(time.time() - started)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in range(gpus)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    pool.shutdown(cancel_futures=True)
    left = len([job for job in jobs([*done, out]) if not only or job[0] in only])
    print(f"{'FAIL: ' + ', '.join(failures) if failures else 'OK'}; {left} runs left" + ("" if left else ": the study is complete"))
    return 1 if failures else 0


def main(argv=None) -> int:
    parser = FailParser(prog="kaggle_delay_study.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--checkpoint", type=Path)
    b.add_argument("--datasets", type=Path)
    s = sub.add_parser("start")
    r = sub.add_parser("run")
    o = sub.add_parser("one")
    d = sub.add_parser("draw")
    d.add_argument("--work", type=Path, required=True)
    d.add_argument("--sim-python", required=True)
    for p in (d, r):
        p.add_argument("--only", action="append", choices=CONDITIONS)
    o.add_argument("--trained", type=Path)
    for p in (s, r, o):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--sim-python", required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--done", type=Path, action="append", default=[])
    r.add_argument("--gpus", type=int, default=1)
    r.add_argument("--hours", type=float, default=11.0, help="stop starting jobs that would end later than this")
    r.add_argument("--first-job-hours", type=float, default=3.5, help="guess for one job until one has been timed")
    o.add_argument("--condition", choices=CONDITIONS, required=True)
    o.add_argument("--seed", type=int, choices=TRAINING_SEEDS, required=True)
    o.add_argument("--data", type=Path, required=True)
    try:
        args = parser.parse_args(argv)
        if args.command == "bundle":
            bundle(args.out, args.checkpoint, args.datasets)
            return 0
        if args.command == "draw":
            return draw(args.work, args.sim_python, args.only)
        args.out.mkdir(parents=True, exist_ok=True)
        if args.command == "run":
            return run(args.out, args.work, args.sim_python, args.done, args.gpus, args.hours, args.first_job_hours, args.only)
        if args.command == "one":
            one(args.condition, args.seed, args.data, args.out, args.sim_python, trained=args.trained)
            return 0
        cell = score(ROOT / "start_checkpoint", "dev", args.out, args.sim_python, "cuda")["trays"][0]
        print(f"STARTING POLICY: {cell['successes']}/{cell['n']} sorted at {MAX_STEPS} steps (gate: 30 to 70 of 100)")
        return 0
    except (Bad, OSError, ValueError, KeyError) as problem:
        print(f"FAIL: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
