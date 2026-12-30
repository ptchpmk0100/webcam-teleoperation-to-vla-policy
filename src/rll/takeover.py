"""Webcam placing sessions for the delay study: full demonstrations or takeover corrections, over a delayed link.

  python -m rll.takeover plan                                        the 18 blocks in their fixed order
  python -m rll.takeover record --block N --policy lerobot:DIR       block N of the plan (20 minutes of wall clock)
  python -m rll.takeover pilot --method demos --delay-ms 400         10 attempts on the pilot seeds, never training data

Methods. `demos`: the operator drives the arm from the start of every attempt. `takeovers`: the starting policy drives, the
operator watches and presses T to take over; from then on the operator drives to the end of the attempt. Only the
operator's part is stored, and only if the cube ends up placed. A policy that places the cube alone adds nothing.

The link (`rll.delay_link`): the picture is late by half of the round trip, and hand, keys and takeover key by the other half. The
policy and the grasp assist run beside the arm and are not delayed. The assist reads the cube's true position from the
simulator, for both methods and at every delay.

Time. A block is wall-clock time, and everything counts: watching, waiting for the link, driving, and the pause between
attempts. The time log says how much went to each. An attempt that the end of the block cuts off is not stored.

Each stored episode begins at the first step the operator controls, with the simulator state of that step, so
`rll.takeover_data check` can replay it. Its clock starts at 0."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np
from teleop_il.assist import AssistedTeleop
from teleop_il.dataset import DatasetWriter, Episode
from teleop_il.env import CONTROL_DT
from teleop_il.expert import GRASP_Z, grasp_point
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN
from teleop_il.teleop import HandFrame, Teleop, TeleopConfig

from rll.delay_link import ROUND_TRIPS_MS, DelayLine, one_way_steps
from rll.pipe_policy import PipePolicy
from rll.place import PlaceEnv
from rll.run_folder import new_run_folder
from rll.seeds import DELAY_OPERATOR_SEEDS, DELAY_PILOT_SEEDS
from rll.tasks import TASKS

METHODS = ("demos", "takeovers")
ROUNDS = 3                                   # every condition once per round
BLOCK_MINUTES = 20.0
ORDER_SEED = 20261230                        # fixes the order of the blocks; chosen once, before any recording
SEEDS_PER_ROUND = len(DELAY_OPERATOR_SEEDS) // ROUNDS
PILOT_ATTEMPTS = 10
MAX_STEPS = 600                              # 30 s for a demonstration, for the policy, and for the operator after a takeover
RESET_SECONDS = 2.0                          # pause between attempts, counted as "resetting"
CLOSED_BELOW = (GRIPPER_CLOSED + GRIPPER_OPEN) / 2      # a gripper target below this counts as closed
PHASES = ("watching", "waiting", "driving", "resetting")
BLOCK_FILE = "block.json"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class Condition:
    method: str
    delay_ms: int

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"no method {self.method!r}; choose from {', '.join(METHODS)}")
        one_way_steps(self.delay_ms)

    @property
    def name(self) -> str:
        return f"{self.method}-{self.delay_ms}"


CONDITIONS = tuple(Condition(m, d) for m in METHODS for d in ROUND_TRIPS_MS)


@dataclass(frozen=True)
class Block:
    number: int                              # 1 to 18, the order in which they are recorded
    round: int                               # 1 to 3
    condition: Condition

    @property
    def seeds(self) -> tuple[int, ...]:
        """Every condition meets the same cube layouts, in the same order; a round has its own."""
        first = (self.round - 1) * SEEDS_PER_ROUND
        return DELAY_OPERATOR_SEEDS[first:first + SEEDS_PER_ROUND]


def plan() -> tuple[Block, ...]:
    rng, blocks = random.Random(ORDER_SEED), []
    for round_ in range(1, ROUNDS + 1):
        order = list(CONDITIONS)
        rng.shuffle(order)
        blocks += [Block(len(blocks) + i, round_, c) for i, c in enumerate(order, start=1)]
    return tuple(blocks)


# ---- what crosses the link ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Picture:
    """What the operator's screen is drawn from: one instant of the simulator plus the arm's own status."""
    qpos: np.ndarray
    qvel: np.ndarray
    mocap_pos: np.ndarray
    ee: np.ndarray
    cube: np.ndarray
    target: np.ndarray
    lift: float                              # height of the cube's lowest point
    gripper_closed: bool
    driver: str                              # "policy", "operator" or "nobody"
    placed: bool = False
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Command:
    """What the operator sends each step."""
    frame: HandFrame
    take_over: bool = False                  # stays true once pressed
    give_up: bool = False


Operator = Callable[[Picture], "Command | None"]           # None ends the attempt and the block (time is up, or Q)


class PlacingTeleop(Teleop):
    """The foundation's hand control. Its workspace box grows to hold the point where the operator gets the arm: a policy can
    be outside it, and clipping to the box would make the arm jump."""

    def resume_from(self, joints) -> None:
        super().resume_from(joints)
        c = self._cfg
        self._cfg = replace(c, low=tuple(np.minimum(c.low, self._target)), high=tuple(np.maximum(c.high, self._target)))


class HandoverAssist(AssistedTeleop):
    """The foundation's grasp assist, able to start in the middle of an episode."""

    def take_over(self, joints, frame: HandFrame) -> None:
        """Continue from `joints` without moving the arm. A closed gripper stays closed until the operator's gripper key
        changes, as after a grasp by the assist, so a cube the policy already holds is not dropped."""
        self.reset()
        self._teleop.resume_from(joints)
        closed = float(joints[5]) < CLOSED_BELOW
        self._holding, self._armed, self._key_at_handback = closed, not closed, frame.close_gripper


# ---- the time log --------------------------------------------------------------------------------------------------------

class TimeLog:
    """Wall-clock seconds per phase. Every interval between two marks belongs to exactly one phase, so they add up."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock, self._last = clock, clock()
        self.start = self._last
        self.seconds = dict.fromkeys(PHASES, 0.0)
        self.step_seconds: list[float] = []

    def mark(self, phase: str, *, step: bool = False) -> None:
        now = self._clock()
        self.seconds[phase] += now - self._last
        if step:
            self.step_seconds.append(now - self._last)
        self._last = now

    @property
    def total(self) -> float:
        return self._last - self.start


# ---- one attempt ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Attempt:
    seed: int
    outcome: str                             # "placed", "policy alone", "gave up", "time limit" or "cut off"
    steps: int
    takeover_step: int | None                # the step at which the operator got control
    episode: Episode | None = None

    def as_json(self) -> dict:
        return {"seed": self.seed, "outcome": self.outcome, "steps": self.steps, "takeover_step": self.takeover_step,
                "stored": self.episode is not None,
                "operator_steps": None if self.episode is None else self.episode.steps}


def _picture(env: PlaceEnv, driver: str, info: dict) -> Picture:
    d = env.data
    return Picture(d.qpos.copy(), d.qvel.copy(), d.mocap_pos.copy(), env.ee_position(), env.cube_position(), env.target_xy,
                   env.lift_height(), bool(d.ctrl[5] < CLOSED_BELOW), driver, bool(env.success()), dict(info))


def _start_state(env: PlaceEnv) -> dict:
    """The simulator state now, as the start of an episode whose clock is 0 and whose success count is empty."""
    return {**env.snapshot(), "time": 0.0, "hold_steps": 0, "succeeded": False}


def _episode(seed: int, start: dict, rows: list[tuple], flagged: bool, fired: int, source: str) -> Episode:
    qpos, qvel, actions, cube, lost, active = (np.array(column) for column in zip(*rows, strict=True))
    return Episode(seed=seed, source=f"{source}+assist" if fired else source, success=True, flagged=flagged,
                   assist_fired=fired, initial_state=start, time=np.arange(len(rows)) * CONTROL_DT, qpos=qpos, qvel=qvel,
                   joint_targets=actions, cube_pose=cube, tracking_lost=lost, assist_active=active)


def run_attempt(env: PlaceEnv, seed: int, condition: Condition, operator: Operator, policy, log: TimeLog, *,
                source: str = "human", max_steps: int = MAX_STEPS) -> Attempt:
    """One attempt from `env.reset(seed)`. `policy` (obs -> six joint targets) drives a `takeovers` attempt until the
    operator's takeover arrives at the arm; in a `demos` attempt the arm waits for the operator's first command."""
    obs = env.reset(seed)
    takeovers = condition.method == "takeovers"
    if takeovers:
        if isinstance(policy, PipePolicy):
            policy.reset(seed)
        elif hasattr(policy, "reset"):
            policy.reset()
    assist = HandoverAssist(PlacingTeleop(), ee=env.ee_position, cube=env.cube_position)
    delay = one_way_steps(condition.delay_ms)
    info: dict = {}
    pictures = DelayLine(delay, before=_picture(env, "policy" if takeovers else "nobody", info))
    commands = DelayLine(delay)
    start, rows, flagged, began, requested = None, [], False, None, not takeovers
    outcome, step = "time limit", 0
    while step < max_steps if began is None else step - began < max_steps:
        driver = "operator" if began is not None else "policy" if takeovers else "nobody"
        sent = operator(pictures.push(_picture(env, driver, info)))
        if sent is None:
            outcome = "cut off"
            break
        requested = requested or sent.take_over
        command = commands.push(sent)
        if command is not None and command.give_up:
            outcome = "gave up"
            break
        if began is None and command is not None and (command.take_over or not takeovers):
            began, start = step, _start_state(env)
            env.restore({**start, "time": float(env.data.time)})         # what a replay of the stored part does
            if takeovers:
                assist.take_over(env.data.ctrl.copy(), command.frame)
        if began is not None:
            out = assist.update(command.frame)
            action, info, flagged = out.joint_targets, out.info, out.flagged
            rows.append((env.data.qpos.copy(), env.data.qvel.copy(), action.copy(), env.cube_pose(), out.tracking_lost,
                         out.info.get("assist") == "active"))
        elif takeovers:
            view = {**obs, "sentence": TASKS["place"].sentences[0]}
            if getattr(policy, "needs_image", False):
                view["image"] = env.render()
            action = np.asarray(policy(view), float)
        else:
            action = env.data.ctrl.copy()                               # the arm holds until the operator is there
        obs = env.step(action)
        log.mark("driving" if began is not None else "waiting" if requested else "watching", step=True)
        step += 1
        if env.success():
            outcome = "policy alone" if began is None else "placed"
            for _ in range(delay):                                      # the operator sees it when the picture arrives
                if operator(pictures.push(_picture(env, driver, info))) is None:
                    break
                log.mark("waiting", step=True)
            break
    episode = _episode(seed, start, rows, flagged, assist.fired, source) if outcome == "placed" else None
    return Attempt(seed, outcome, step, began, episode)


# ---- one block -----------------------------------------------------------------------------------------------------------

def _timing(log: TimeLog) -> dict | None:
    if not log.step_seconds:
        return None
    ms = 1000 * np.asarray(log.step_seconds)
    return {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)), "steps": len(ms)}


def run_block(env, condition: Condition, seeds, new_operator, policy, folder: Path, *, seconds: float | None = None,
              attempts: int | None = None, source: str = "human", clock=time.monotonic, wait=time.sleep,
              record: dict | None = None) -> dict:
    """Attempts over `seeds` until `seconds` of `clock` have passed or `attempts` are done, stored in `folder`.

    `new_operator(deadline)` makes the operator of one attempt; `deadline` is a clock time or None. The dataset and
    `block.json` are written even after Ctrl-C or a crash, with `complete` false."""
    writer, log, done = DatasetWriter(folder / "dataset"), TimeLog(clock), []
    deadline = None if seconds is None else log.start + seconds
    complete, stopped = False, False
    try:
        for index, seed in enumerate(seeds):
            if attempts is not None and index >= attempts:
                break
            if index:
                wait(RESET_SECONDS)
                log.mark("resetting")
            if deadline is not None and clock() >= deadline:
                break
            attempt = run_attempt(env, seed, condition, new_operator(deadline), policy, log, source=source)
            log.mark("resetting")
            done.append(attempt)
            if attempt.episode is not None:
                writer.add(attempt.episode)
            print(f"attempt {len(done)}, seed {seed}: {attempt.outcome} after {attempt.steps * CONTROL_DT:.1f} s", flush=True)
            if attempt.outcome == "cut off":
                stopped = deadline is None or clock() < deadline         # Q, not the end of the block
                break
        else:
            if deadline is not None:
                raise RuntimeError(f"all {len(seeds)} seeds of this block are used before its time is up")
        complete = not stopped
    finally:
        steps = _timing(log)
        result = {"format_version": FORMAT_VERSION, **(record or {}), "condition": condition.name, "method": condition.method,
                  "delay_ms": condition.delay_ms, "source": source, "complete": complete, "seconds": log.total,
                  "asked_seconds": seconds, "time_log_seconds": log.seconds, "step_ms": steps,
                  "delay_ms_at_median_step": None if steps is None else 2 * one_way_steps(condition.delay_ms) * steps["p50"],
                  "stored": sum(a.episode is not None for a in done), "attempts": [a.as_json() for a in done]}
        writer.close({"task": "place", "condition": condition.name, "attempted_seeds": [a.seed for a in done]})
        (folder / BLOCK_FILE).write_text(json.dumps(result, indent=2) + "\n")
    return result


# ---- a scripted operator, for tests and dry runs -------------------------------------------------------------------------

class ScriptedOperator:
    """Places the cube through hand frames and keys, reading only the (late) picture. It exists to test the plumbing; how
    well or fast it does says nothing about a person.

    It nudges a virtual hand towards the next waypoint by a small share of the error it sees, so it stays stable at 400 ms."""

    GAIN, MAX_NUDGE, CARRY_Z = 0.05, 0.012, 0.11

    def __init__(self, take_over_after: int | None = None, deadline: float | None = None, clock=time.monotonic) -> None:
        self._config, self._after = TeleopConfig(), take_over_after
        self._deadline, self._clock = deadline, clock
        self._hand, self._step, self._closed, self._phase, self._key_step = np.zeros(3), 0, False, "reach", -100

    def _press(self) -> None:
        self._closed, self._key_step = not self._closed, self._step

    def _waypoint(self, seen: Picture) -> np.ndarray:
        cube, target = seen.cube, np.array([*seen.target, seen.cube[2]])
        held = seen.lift > 0.005 and seen.gripper_closed
        settled = self._step - self._key_step > 45                # longer than the assist plus the longest link
        place = grasp_point(target, GRASP_Z)
        if self._phase == "reach":
            above = grasp_point(cube, 0.09)
            if held:
                self._phase = "carry"
            elif self._closed and settled:                       # the grasp has finished, or the hand closed on nothing
                if seen.info.get("holding") or seen.gripper_closed:
                    self._phase = "carry"
            elif not self._closed and settled and np.linalg.norm(seen.ee[:2] - above[:2]) < 0.02 and seen.ee[2] < 0.11:
                self._press()
            return above
        if self._phase == "carry":
            if np.linalg.norm(seen.ee[:2] - place[:2]) < 0.006:
                self._phase = "lower"
            up = seen.ee[2] > 0.08
            return np.array([*(place[:2] if up else seen.ee[:2]), self.CARRY_Z])
        if self._phase == "lower":
            if seen.ee[2] < GRASP_Z + 0.006:
                self._phase = "leave"
                self._closed, self._key_step = False, self._step
            return place
        return np.array([place[0], place[1], self.CARRY_Z]) if self._step - self._key_step > 12 else seen.ee

    def __call__(self, seen: Picture) -> Command | None:
        if self._deadline is not None and self._clock() >= self._deadline:
            return None
        taking = self._after is None or self._step >= self._after
        assisting = seen.info.get("assist") == "active"
        if seen.info.get("holding") and not self._closed and self._phase in ("reach", "carry"):
            self._closed = True                                   # as the window does: show the held gripper as closed
        if taking and seen.driver == "operator" and not assisting:
            error = self._waypoint(seen) - seen.ee
            self._hand += np.clip(self.GAIN * error, -self.MAX_NUDGE, self.MAX_NUDGE)
        dx, dy, dz = self._hand
        image = np.full((21, 3), 0.5)
        image[:, 0] += dy / self._config.gain_y
        image[:, 1] -= dz / self._config.gain_z
        frame = HandFrame(self._step * CONTROL_DT, image, None, taking, self._closed, float(dx))
        self._step += 1
        return Command(frame, take_over=taking)


# ---- the webcam operator -------------------------------------------------------------------------------------------------

class PictureView:
    """The operator's late picture in the shape the foundation's window draws: `model`, `data` and `ee_position()`."""

    def __init__(self, model) -> None:
        self.model, self.data = model, mujoco.MjData(model)
        self._ee = np.zeros(3)

    def show(self, seen: Picture) -> None:
        self.data.qpos[:], self.data.qvel[:], self.data.mocap_pos[:] = seen.qpos, seen.qvel, seen.mocap_pos
        mujoco.mj_forward(self.model, self.data)
        self._ee = seen.ee

    def ee_position(self) -> np.ndarray:
        return self._ee.copy()


def apply_key(key: int, state: dict, method: str) -> bool:
    """One key press on the operator's state; false means quit. T and N are new, the rest are the foundation's keys."""
    from teleop_il import live
    ch = chr(key).lower() if 32 < key < 127 else ""
    if ch == "t":
        if method == "takeovers" and not state["take_over"]:
            state["take_over"] = state["engaged"] = True
    elif ch == "n":
        state["give_up"] = True
    elif ch != "r":
        return live.apply_key(key, state, None)
    return True


def _lines(seen: Picture, state: dict, condition: Condition, left: float | None) -> list[str]:
    if condition.method == "takeovers" and seen.driver == "policy":
        who = "takeover sent" if state["take_over"] else "POLICY drives: T takes over"
    else:
        who = "YOU drive"
    assist = seen.info.get("assist", "off")
    return [who, f"{condition.method}, {condition.delay_ms} ms added", *([] if left is None else [f"{max(left, 0) / 60:.1f} min left"]),
            "clutch ENGAGED (SPACE releases)" if state["engaged"] else "clutch released: press SPACE",
            f"gripper {'CLOSED' if state['key_closed'] else 'open'} (G)   forward {100 * state['forward']:+.1f} cm (W/S)",
            f"assist {'ACTIVE' if assist == 'active' else 'ready: press G' if assist == 'ready' else '-'}",
            "put the cube on the blue disc, let go, move away", "N gives up   Q quits the block"]


@contextmanager
def webcam_operators(model, condition: Condition, device: int = 0, size: tuple[int, int] = (640, 480)):
    """Yields `new_operator(deadline)` for `run_block`, on the webcam, the hand tracker and one window."""
    import cv2
    from teleop_il import live
    from teleop_il.display import Display
    with ExitStack() as cleanup:
        try:
            tracker = live.HandTracker(model_path=live.MODEL_PATH)
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"{live.MODEL_PATH}: {error}") from error
        cleanup.callback(tracker.close)
        camera = live.LatestFrameCamera(live.Camera(device=device, width=size[0], height=size[1]))
        cleanup.callback(camera.close)
        live.plain_letter_keys()
        view = PictureView(model)
        display = Display(view)
        cleanup.callback(display.close)
        cleanup.callback(cv2.destroyAllWindows)
        last_ms = -1

        def new_operator(deadline):
            state = {"engaged": False, "key_closed": False, "forward": 0.0, "take_over": condition.method == "demos",
                     "give_up": False}
            began = due = time.monotonic()

            def operate(seen: Picture) -> Command | None:
                nonlocal due, last_ms
                time.sleep(max(0.0, due - time.monotonic()))
                due = max(due, time.monotonic()) + CONTROL_DT      # after a late step, keep the pace instead of hurrying
                ok, image = camera.read()
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    return None
                last_ms = max(last_ms + 1, int(now * 1000))
                hand = tracker.detect(image, last_ms) if ok else None
                live.sync_gripper_key(state, seen.info)
                view.show(seen)
                assist = seen.info.get("assist", "off")
                banner = "PLACED!" if seen.placed else ""
                left = None if deadline is None else deadline - now
                cv2.imshow("placing (Q quits)", display.compose(image if ok else None, _lines(seen, state, condition, left),
                                                                assist=assist, banner=banner))
                if not apply_key(cv2.waitKey(1) & 0xFF, state, condition.method):
                    return None
                args = (state["engaged"], state["key_closed"], state["forward"])
                t = now - began
                frame = HandFrame(t, None, None, *args) if hand is None else live.landmarks_to_frame(t, hand, *args)
                return Command(frame, state["take_over"], state["give_up"])

            return operate

        yield new_operator


# ---- command line --------------------------------------------------------------------------------------------------------

def recorded_blocks(runs_dir: Path) -> dict[int, Path]:
    """Block number -> folder of every COMPLETE study block under `runs_dir`."""
    found: dict[int, Path] = {}
    for path in sorted(Path(runs_dir).glob(f"*-delay-block-*/{BLOCK_FILE}")):
        try:
            data = json.loads(path.read_text())
            number, complete, human = data["block"], data["complete"], data["source"] == "human"
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
            raise ValueError(f"{path}: {type(error).__name__}: {error}") from error
        if not (complete and human):
            continue
        if number in found:
            raise ValueError(f"block {number} is recorded twice: {found[number]} and {path.parent}")
        found[number] = path.parent
    return found


def _run(args, argv, condition: Condition, seeds, name: str, limits: dict, record: dict) -> int:
    from rll.policy_harness import _Policies, parse_policy
    if condition.method == "takeovers":
        if not args.policy:
            raise ValueError("a takeovers block needs --policy, for example lerobot:CHECKPOINT_DIR")
        parse_policy(args.policy)
    env, policies = PlaceEnv(), _Policies()
    try:
        policy = policies.get(args.policy, "place", env) if condition.method == "takeovers" else None
        if policy is not None and getattr(policy, "needs_image", False):    # load and warm up before the clock starts
            policy.reset()
            policy({**env.reset(seeds[0]), "image": env.render(), "sentence": TASKS["place"].sentences[0]})
        record = {**record, "policy": args.policy if policy is not None else None,
                  "command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.takeover", *argv]}
        with ExitStack() as stack:
            if args.dry_run:
                steps = 40 if condition.method == "takeovers" else None

                def new_operator(deadline):
                    return ScriptedOperator(steps, deadline)
                options = {"source": "synthetic", "wait": lambda seconds: None}
            else:
                new_operator, options = stack.enter_context(
                    webcam_operators(env.model, condition, args.camera_device, args.camera_size)), {}
            folder = new_run_folder(args.runs_dir, f"{name}-dry-run" if args.dry_run else name)
            print(f"recording {condition.name} to {folder}", flush=True)
            result = run_block(env, condition, seeds, new_operator, policy, folder, record=record, **limits, **options)
    finally:
        policies.close()
    log = result["time_log_seconds"]
    print(f"{'done' if result['complete'] else 'STOPPED EARLY'}: {result['stored']} episodes stored from "
          f"{len(result['attempts'])} attempts in {result['seconds'] / 60:.1f} min ("
          + ", ".join(f"{phase} {seconds:.0f} s" for phase, seconds in log.items()) + ")")
    return 0 if result["complete"] else 1


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _size(text: str) -> tuple[int, int]:
    width, _, height = text.lower().partition("x")
    if not (width.isdigit() and height.isdigit() and 160 <= int(width) <= 4096 and 160 <= int(height) <= 4096):
        raise ValueError(f"--camera-size must look like 1280x720 (each side 160 to 4096), got {text!r}")
    return int(width), int(height)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _ArgumentParser(prog="rll.takeover", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="print the 18 blocks in order")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--policy", default=None, help="the starting policy of a takeovers block, e.g. lerobot:CHECKPOINT_DIR")
    shared.add_argument("--runs-dir", type=Path, default=Path("runs"))
    shared.add_argument("--camera-device", type=int, default=0, help="webcam number, /dev/videoN")
    shared.add_argument("--camera-size", default="640x480")
    shared.add_argument("--dry-run", action="store_true", help="a scripted operator instead of the webcam; never study data")
    record = sub.add_parser("record", parents=[shared], help="record one block of the plan")
    record.add_argument("--block", type=int, required=True)
    record.add_argument("--minutes", type=float, default=None, help="dry runs only: a shorter block")
    pilot = sub.add_parser("pilot", parents=[shared], help="record attempts on the pilot seeds")
    pilot.add_argument("--method", choices=METHODS, required=True)
    pilot.add_argument("--delay-ms", type=int, choices=ROUND_TRIPS_MS, required=True)
    pilot.add_argument("--attempts", type=int, default=PILOT_ATTEMPTS)
    pilot.add_argument("--practice", action="store_true", help="warm-up on other seeds, not read by the pilot gates")
    try:
        args = parser.parse_args(argv)
        if args.command == "plan":
            for block in plan():
                print(f"block {block.number:2d}  round {block.round}  {block.condition.name:14s} seeds {block.seeds[0]}-{block.seeds[-1]}")
            return 0
        args.camera_size = _size(args.camera_size)
        if args.command == "pilot":
            if not 1 <= args.attempts <= PILOT_ATTEMPTS:
                raise ValueError(f"--attempts is 1 to {PILOT_ATTEMPTS}")
            condition = Condition(args.method, args.delay_ms)
            # Each pilot cell has its own ten layouts, so a later cell is not rehearsed; practice has the block's last ten.
            cell = len(DELAY_PILOT_SEEDS) // PILOT_ATTEMPTS - 1 if args.practice else CONDITIONS.index(condition)
            seeds = DELAY_PILOT_SEEDS[cell * PILOT_ATTEMPTS:(cell + 1) * PILOT_ATTEMPTS]
            name = "delay-practice" if args.practice else "delay-pilot"
            return _run(args, argv, condition, seeds, name, {"attempts": args.attempts}, {"block": None, "round": None})
        blocks = {b.number: b for b in plan()}
        if args.block not in blocks:
            raise ValueError(f"--block is 1 to {len(blocks)}")
        if args.minutes is not None and not (args.dry_run and math.isfinite(args.minutes) and args.minutes > 0):
            raise ValueError("--minutes is for dry runs only, and positive: every counted block has the same length")
        block = blocks[args.block]
        if not args.dry_run:
            done = recorded_blocks(args.runs_dir)
            if block.number in done:
                raise ValueError(f"block {block.number} is already recorded in {done[block.number]}")
            missing = [n for n in range(1, block.number) if n not in done]
            if missing:
                raise ValueError(f"the order is fixed: block {missing[0]} comes first")
        minutes = BLOCK_MINUTES if args.minutes is None else args.minutes
        return _run(args, argv, block.condition, block.seeds, f"delay-block-{block.number:02d}", {"seconds": 60 * minutes},
                    {"block": block.number, "round": block.round})
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"FAIL: {' '.join(str(error).splitlines())}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
