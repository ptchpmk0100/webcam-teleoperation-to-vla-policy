"""Webcam sorting sessions for the delay study, over a delayed link: rescues of a failing policy, and full demonstrations.

The task is the tray scene (`rll.sort_scene`): put the green cube in the RIGHT tray.

  python -m rll.takeover plan                                        the 4 blocks in their fixed order
  python -m rll.takeover record --block N --policy lerobot:DIR       block N of the plan (20 minutes of wall clock)
  python -m rll.takeover pilot --method demos --delay-ms 400         10 attempts on the pilot seeds, never training data
  python -m rll.takeover pilot --method handback --delay-ms 0 --rescues 10 --policy lerobot:DIR     until 10 rescues are done

Methods. `demos`: the operator drives the arm from the start of every attempt. `takeovers`: the starting policy drives, the
operator watches and presses T to take over; from then on the operator drives to the end of the attempt. Only the
operator's part is stored, and only if the cube ends up in the tray. A policy that sorts the cube alone adds nothing.
`handback`: as `takeovers`, but once the cube is held at least 5 cm up the operator presses H and the policy, reset, drives on.
If it fails again the operator can take over again; each of the operator's parts is stored as an episode of its own.

The link (`rll.delay_link`): the picture is late by half of the round trip, and hand, keys and takeover key by the other half. The
policy and the gripper gate run beside the arm and are not delayed. The gate lets the gripper close only near the cube, whose
true position it reads from the simulator, for both methods and at every delay. It never moves the arm: the operator grasps.

Time. A block is wall-clock time, and everything counts: watching, waiting for the link, driving, and the pause between
attempts. The time log says how much went to each. An attempt that the end of the block cuts off is not stored.

Each stored episode begins at the first step the operator controls, with the simulator state of that step, so
`rll.takeover_data check` can replay it. Its clock starts at 0."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np
from teleop_il.dataset import DatasetWriter, Episode
from teleop_il.env import CONTROL_DT
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN
from teleop_il.teleop import HandFrame, TeleopOutput

from rll.delay_link import ROUND_TRIPS_MS, DelayLine, one_way_steps
from rll.pipe_policy import PipePolicy
from rll.run_folder import new_run_folder
from rll.seeds import DELAY_OPERATOR_SEEDS, DELAY_PILOT_SEEDS, DELAY_RESCUE_PILOT_SEEDS
from rll.sort_expert import GRASP_Z, HOVER_Z, AutoTurnArmController, grasp_point
from rll.sort_scene import (
    CAMERAS,
    CUBE_HALF,
    OBJECTS,
    TARGET_OBJECT,
    TRAYS,
    SortEnv,
    sentence_for,
)
from rll.sort_teleop import SORT_TELEOP_CONFIG, SortAssist, SortDisplay, SortTeleop

TRAY = "right"
SENTENCE = sentence_for(TRAY)
GAIN_SCALE = 1.5                             # hand-to-arm gain of the earlier right-tray sessions
# The older sessions' box ended at y = -0.17, short of the grasp point of the cubes nearest the source tray's far wall.
HAND_CONFIG = replace(SORT_TELEOP_CONFIG, low=(0.03, -0.215, 0.015), gain_y=GAIN_SCALE * SORT_TELEOP_CONFIG.gain_y,
                      gain_z=GAIN_SCALE * SORT_TELEOP_CONFIG.gain_z)
METHODS = ("demos", "takeovers", "handback")
RESCUES = ("takeovers", "handback")          # the policy starts, the operator steps in
HAND_BACK_LIFT = 0.05                        # metres between the table and the cube's lowest point
BLOCK_MINUTES = 20.0
BLOCK_ORDER = ("takeovers", "handback", "handback", "takeovers")      # A B B A, so practice favours neither
EXTRA_ORDER = ("handback", "takeovers")      # the extra pair, round 3: practice, if any, favours takeovers
SEEDS_PER_ROUND = 200                        # a round is one block of each method, on the same cube layouts
PILOT_ATTEMPTS = 10
RECHECK_DELAYS = (400, 0, 400, 0)             # the second reading of pilot gate 2: demos, in this order (docs/BARS.md)
WINDOW = "sorting (Q quits)"
RECHECK_CELLS = (4, 5, 6, 7)                  # its pilot seed blocks, none of them used by another pilot cell
MAX_STEPS = 800                              # 40 s for a demonstration, for the policy, and for the operator after a takeover
RESET_SECONDS = 2.0                          # pause between attempts, counted as "resetting"
BACK_WITHIN = 0.05                           # metres from the start position that count as moved back after a takeover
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


CONDITIONS = tuple(Condition(m, 0) for m in RESCUES)                  # what the main study compares, without added delay
PILOT_CELLS = tuple(Condition(m, d) for m in ("demos", "takeovers") for d in ROUND_TRIPS_MS)     # each has its own layouts


@dataclass(frozen=True)
class Block:
    number: int                              # 1 to 6, the order in which they are recorded
    round: int                               # 1 or 2, 3 for the extra pair
    condition: Condition

    @property
    def seeds(self) -> tuple[int, ...]:
        """Both methods meet the same cube layouts, in the same order; a round has its own."""
        first = (self.round - 1) * SEEDS_PER_ROUND
        return DELAY_OPERATOR_SEEDS[first:first + SEEDS_PER_ROUND]


def plan() -> tuple[Block, ...]:
    return tuple(Block(n, (n + 1) // 2, Condition(method, 0)) for n, method in enumerate(BLOCK_ORDER, start=1))


def extra_plan() -> tuple[Block, ...]:
    """Blocks 5 and 6 (docs/BARS.md, 2027-01-02). Reported beside the four of `plan()`, never pooled into its result."""
    return tuple(Block(n, 3, Condition(method, 0)) for n, method in enumerate(EXTRA_ORDER, start=len(BLOCK_ORDER) + 1))


# ---- what crosses the link ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Picture:
    """What the operator's screen is drawn from: one instant of the simulator plus the arm's own status."""
    qpos: np.ndarray
    qvel: np.ndarray
    ee: np.ndarray
    cube: np.ndarray
    target: np.ndarray
    lift: float                              # height of the cube's lowest point
    gripper_closed: bool
    driver: str                              # "policy", "operator" or "nobody"
    sorted: bool = False
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Command:
    """What the operator sends each step."""
    frame: HandFrame
    take_over: bool = False                  # stays true from T until H
    hand_back: bool = False                  # true for the one step in which H was pressed
    give_up: bool = False


Operator = Callable[[Picture], "Command | None"]           # None ends the attempt and the block (time is up, or Q)


class TrayTeleop(SortTeleop):
    """The sorting hand control. Its workspace box grows to hold the point where the operator gets the arm: a policy can be
    outside it, and clipping to the box would make the arm jump."""

    def resume_from(self, joints) -> None:
        super().resume_from(joints)
        c = self._cfg
        self._cfg = replace(c, low=tuple(np.minimum(c.low, self._target)), high=tuple(np.maximum(c.high, self._target)))


class OperatorControl:
    """Hand control and gripper gate of one attempt, able to start in the middle of an episode."""

    def __init__(self, env: SortEnv) -> None:
        auto_turn = getattr(env, "auto_turn", False)
        self._env, self._teleop, self._gate = env, TrayTeleop(HAND_CONFIG), SortAssist(auto_turn)
        if auto_turn:
            self._teleop._arm = AutoTurnArmController()
            self._teleop.reset()
        self._kept_closed = False
        self._home: np.ndarray | None = None
        self._back: np.ndarray | None = None                 # the point still to move back to, after a takeover
        self.moved_back: bool | None = None                  # None until a takeover

    def start_here(self) -> None:
        """Call at the start of an episode: where the arm is now is the familiar position to move back to on a takeover."""
        self._home = self._env.ee_position().copy()

    @property
    def fired(self) -> int:
        return self._gate.fired

    def take_over(self, joints) -> None:
        """Continue from `joints` without moving the arm. A closed gripper stays closed until the operator has closed their own
        (G) and opened it again, so a cube the policy already holds is not dropped."""
        self._teleop.resume_from(joints)
        self._kept_closed = float(joints[5]) < CLOSED_BELOW
        self._back, self.moved_back = self._home, False

    def update(self, frame: HandFrame) -> TeleopOutput:
        out = self._teleop.update(frame)
        if self._back is not None and np.linalg.norm(self._env.ee_position() - self._back) <= BACK_WITHIN:
            self._back, self.moved_back = None, True
        back = {} if self._back is None else {"back": self._back}
        if self._kept_closed:
            if out.joint_targets[5] != GRIPPER_CLOSED:
                joints = out.joint_targets.copy()
                joints[5] = GRIPPER_CLOSED
                return replace(out, joint_targets=joints, info={**out.info, **back, "assist": "off", "holding": True, "kept": True})
            self._kept_closed, self._gate._holding = False, True
        out = self._gate.update(out, ee=self._env.ee_position(), cube=self._env.cube_position())
        return replace(out, info={**out.info, **back, "holding": self._gate._holding})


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
    outcome: str                             # "sorted", "policy alone", "gave up", "time limit" or "cut off"
    steps: int
    takeover_step: int | None                # the step at which the operator got control
    episodes: tuple[Episode, ...] = ()       # one per part the operator drove
    moved_back: bool | None = None           # whether the arm reached the start position again after every takeover
    parts: tuple[dict, ...] = ()             # the operator's parts, in order: first step, steps, how it ended
    seconds: dict = field(default_factory=dict)              # wall clock of this attempt per phase

    @property
    def episode(self) -> Episode | None:
        return self.episodes[0] if self.episodes else None

    def as_json(self) -> dict:
        return {"seed": self.seed, "outcome": self.outcome, "steps": self.steps, "takeover_step": self.takeover_step,
                "moved_back": self.moved_back, "stored": bool(self.episodes),
                "operator_steps": sum(e.steps for e in self.episodes) if self.episodes else None,
                "takeovers": len(self.parts), "parts": list(self.parts), "seconds": self.seconds}


def _picture(env: SortEnv, driver: str, info: dict) -> Picture:
    d = env.data
    return Picture(d.qpos.copy(), d.qvel.copy(), env.ee_position(), env.cube_position(), np.array(TRAYS[TRAY].center_xy),
                   env.lift_height(), bool(d.ctrl[5] < CLOSED_BELOW), driver, bool(env.success()), dict(info))


def _start_state(env: SortEnv) -> dict:
    """The simulator state now, as the start of an episode whose clock is 0 and whose success count is empty. The tray is not
    stored (it is always TRAY): a dataset holds numbers only."""
    return {**{k: v for k, v in env.snapshot().items() if k != "target_tray"}, "time": 0.0, "hold_steps": 0, "succeeded": False}


def _episode(seed: int, start: dict, rows: list[tuple], flagged: bool, fired: int, source: str) -> Episode:
    qpos, qvel, actions, cube, lost, active = (np.array(column) for column in zip(*rows, strict=True))
    return Episode(seed=seed, source=f"{source}+assist" if fired else source, success=True, flagged=flagged,
                   assist_fired=fired, initial_state=start, time=np.arange(len(rows)) * CONTROL_DT, qpos=qpos, qvel=qvel,
                   joint_targets=actions, cube_pose=cube, tracking_lost=lost, assist_active=active)


def run_attempt(env: SortEnv, seed: int, condition: Condition, operator: Operator, policy, log: TimeLog, *,
                source: str = "human", max_steps: int = MAX_STEPS) -> Attempt:
    """One attempt from `env.reset(seed)`. `policy` (obs -> six joint targets) drives a `takeovers` attempt until the
    operator's takeover arrives at the arm; in a `demos` attempt the arm waits for the operator's first command. In a `handback`
    attempt the control can change hands several times, and `max_steps` holds for each turn."""
    obs = env.reset(seed, tray=TRAY)
    takeovers = condition.method in RESCUES
    before = dict(log.seconds)

    def fresh_policy() -> None:
        if isinstance(policy, PipePolicy):
            policy.reset(seed)
        elif hasattr(policy, "reset"):
            policy.reset()

    if takeovers:
        fresh_policy()
    control = OperatorControl(env)
    control.start_here()
    delay = one_way_steps(condition.delay_ms)
    info: dict = {}
    pictures = DelayLine(delay, before=_picture(env, "policy" if takeovers else "nobody", info))
    commands = DelayLine(delay)
    start, rows, flagged, began, requested = None, [], False, None, not takeovers
    outcome, step, turn = "time limit", 0, 0                       # `turn` is the step at which the present driver began
    parts, stored, moved = [], [], []

    def end_part(how: str) -> None:
        fired = control.fired - sum(e.assist_fired for e in stored)
        parts.append({"takeover_step": began, "steps": len(rows), "end": how})
        if rows:
            stored.append(_episode(seed, start, rows, flagged, fired, source))
        if control.moved_back is not None:
            moved.append(control.moved_back)

    while step - turn < max_steps:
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
            began, turn, start, rows = step, step, _start_state(env), []
            env.restore({**start, "time": float(env.data.time), "target_tray": TRAY})         # what a replay of the stored part does
            if takeovers:
                control.take_over(env.data.ctrl.copy())
        elif (condition.method == "handback" and began is not None and command.hand_back and env.lift_height() >= HAND_BACK_LIFT
              and env.data.ctrl[5] < CLOSED_BELOW):
            end_part("handed back")
            began, turn, rows, info, requested = None, step, [], {}, False
            fresh_policy()
        if began is not None:
            out = control.update(command.frame)
            action, info, flagged = out.joint_targets, out.info, out.flagged
            rows.append((env.data.qpos.copy(), env.data.qvel.copy(), action.copy(), env.cube_pose(), out.tracking_lost,
                         out.info.get("assist") == "active"))
        elif takeovers:
            view = {**obs, "sentence": SENTENCE}
            if getattr(policy, "needs_image", False):
                view["images"] = {camera: env.render(camera) for camera in CAMERAS}
            action = np.asarray(policy(view), float)
        else:
            action = env.data.ctrl.copy()                               # the arm holds until the operator is there
        obs = env.step(action)
        log.mark("driving" if began is not None else "waiting" if requested else "watching", step=True)
        step += 1
        if env.success():
            outcome = "policy alone" if began is None and not parts else "sorted"
            for _ in range(delay):                                      # the operator sees it when the picture arrives
                if operator(pictures.push(_picture(env, driver, info))) is None:
                    break
                log.mark("waiting", step=True)
            break
    if began is not None:
        end_part(outcome)
    seconds = {phase: log.seconds[phase] - before[phase] for phase in PHASES}
    return Attempt(seed, outcome, step, parts[0]["takeover_step"] if parts else None, tuple(stored) if outcome == "sorted" else (),
                   all(moved) if moved else None, tuple(parts), seconds)


# ---- one block -----------------------------------------------------------------------------------------------------------

def _timing(log: TimeLog) -> dict | None:
    if not log.step_seconds:
        return None
    ms = 1000 * np.asarray(log.step_seconds)
    return {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)), "steps": len(ms)}


def run_block(env, condition: Condition, seeds, new_operator, policy, folder: Path, *, seconds: float | None = None,
              attempts: int | None = None, rescues: int | None = None, source: str = "human", clock=time.monotonic, wait=time.sleep,
              record: dict | None = None) -> dict:
    """Attempts over `seeds` until `seconds` of `clock` have passed, or `attempts` are done, or the operator has taken over in
    `rescues` of them; stored in `folder`.

    `new_operator(deadline)` makes the operator of one attempt; `deadline` is a clock time or None. The dataset and
    `block.json` are written even after Ctrl-C or a crash, with `complete` false."""
    writer, log, done = DatasetWriter(folder / "dataset"), TimeLog(clock), []
    deadline = None if seconds is None else log.start + seconds
    complete, stopped = False, False
    try:
        for index, seed in enumerate(seeds):
            if attempts is not None and index >= attempts or rescues is not None and sum(bool(a.parts) for a in done) >= rescues:
                break
            if index:
                wait(RESET_SECONDS)
                log.mark("resetting")
            if deadline is not None and clock() >= deadline:
                break
            attempt = run_attempt(env, seed, condition, new_operator(deadline), policy, log, source=source)
            log.mark("resetting")
            done.append(attempt)
            for episode in attempt.episodes:
                writer.add(episode)
            print(f"attempt {len(done)}, seed {seed}: {attempt.outcome} after {attempt.steps * CONTROL_DT:.1f} s", flush=True)
            if attempt.outcome == "cut off":
                stopped = deadline is None or clock() < deadline         # Q, not the end of the block
                break
        else:
            if deadline is not None or rescues is not None and sum(bool(a.parts) for a in done) < rescues:
                raise RuntimeError(f"all {len(seeds)} seeds of this block are used before it is done")
        complete = not stopped
    finally:
        steps = _timing(log)
        result = {"format_version": FORMAT_VERSION, **(record or {}), "condition": condition.name, "method": condition.method,
                  "delay_ms": condition.delay_ms, "source": source, "complete": complete, "seconds": log.total,
                  "asked_seconds": seconds, "time_log_seconds": log.seconds, "step_ms": steps,
                  "delay_ms_at_median_step": None if steps is None else 2 * one_way_steps(condition.delay_ms) * steps["p50"],
                  "stored": sum(len(a.episodes) for a in done), "attempts": [a.as_json() for a in done]}
        writer.close({"task": "sort", "tray": TRAY, "condition": condition.name, "attempted_seeds": [a.seed for a in done]})
        (folder / BLOCK_FILE).write_text(json.dumps(result, indent=2) + "\n")
    return result


# ---- a scripted operator, for tests and dry runs -------------------------------------------------------------------------

class ScriptedOperator:
    """Sorts the cube through hand frames and keys, reading only the (late) picture. It exists to test the plumbing; how
    well or fast it does says nothing about a person.

    It nudges a virtual hand towards the next waypoint by a small share of the error it sees, so it stays stable at 400 ms."""

    GAIN, MAX_NUDGE, KEY_STEPS, PATIENCE, RETAKE = 0.05, 0.012, 30, 450, 200  # KEY_STEPS: the gripper's travel plus the longest link

    def __init__(self, take_over_after: int | None = None, deadline: float | None = None, clock=time.monotonic,
                 auto_turn: bool = False, hand_back: bool = False) -> None:
        self._auto_turn, self._hand_back, self._handed = auto_turn, hand_back, None
        self._after, self._deadline, self._clock = take_over_after, deadline, clock
        self._hand, self._step, self._closed, self._phase, self._key_step = np.zeros(3), 0, False, "hover", -100
        self._pick = None

    def _press(self, closed: bool) -> None:
        self._closed, self._key_step = closed, self._step

    def _waypoint(self, seen: Picture) -> np.ndarray:
        waited = self._step - self._key_step > self.KEY_STEPS
        place = grasp_point([*seen.target, 0.0], auto_turn=self._auto_turn)
        if self._phase == "hover":
            if seen.gripper_closed and seen.lift > 0.03:         # taken over with the cube in the gripper
                self._closed, self._phase = True, "carry"
            elif seen.gripper_closed and waited:                 # taken over with a closed, empty gripper
                self._press(False)
            goal = grasp_point(seen.cube, HOVER_Z, auto_turn=self._auto_turn)
            if not seen.gripper_closed and np.linalg.norm(seen.ee - goal) < 0.006:
                self._phase = "down"
            return goal
        if self._phase == "down":
            goal = grasp_point(seen.cube, GRASP_Z, auto_turn=self._auto_turn)
            if np.linalg.norm(seen.ee[:2] - goal[:2]) < 0.008 and seen.ee[2] < goal[2] + 0.008:
                self._pick, self._phase = goal, "close"
                self._press(True)
            return goal
        if self._phase == "close":
            if waited:
                self._phase = "lift"
            return self._pick
        if self._phase == "lift":
            goal = np.array([*self._pick[:2], HOVER_Z])
            if np.linalg.norm(seen.ee - goal) < 0.015:
                self._phase = "carry"
            return goal
        if self._phase == "carry":
            goal = np.array([*place[:2], HOVER_Z])
            if np.linalg.norm(seen.ee - goal) < 0.012:
                self._phase = "lower"
            return goal
        if self._phase == "lower":
            if seen.lift < 0.006:                                # it stands on the tray's floor
                self._phase = "leave"
                self._press(False)
            return place
        return np.array([*place[:2], HOVER_Z]) if waited else seen.ee

    def __call__(self, seen: Picture) -> Command | None:
        if self._deadline is not None and self._clock() >= self._deadline:
            return None
        taking = self._after is None or self._step >= self._after
        back = False
        if self._hand_back and self._handed is None and self._phase == "carry" and seen.lift > HAND_BACK_LIFT + 0.01:
            back, self._handed = True, self._step                # hand back once; if the policy does not finish, take over again
        if self._handed is not None and not back:
            taking = self._step >= self._handed + self.RETAKE
            if self._step == self._handed + self.RETAKE:
                self._hand, self._phase = np.zeros(3), "hover"
        if taking and seen.driver == "operator":
            error = self._waypoint(seen) - seen.ee
            self._hand += np.clip(self.GAIN * error, -self.MAX_NUDGE, self.MAX_NUDGE)
        dx, dy, dz = self._hand
        image = np.full((21, 3), 0.5)
        image[:, 0] += dy / HAND_CONFIG.gain_y
        image[:, 1] -= dz / HAND_CONFIG.gain_z
        frame = HandFrame(self._step * CONTROL_DT, image, None, taking, self._closed, float(dx))
        self._step += 1
        patience = self.PATIENCE + (0 if self._handed is None else self._handed + self.RETAKE)
        return Command(frame, take_over=taking and not back, hand_back=back, give_up=self._step > (self._after or 0) + patience)


# ---- the webcam operator -------------------------------------------------------------------------------------------------

class PictureView:
    """The operator's late picture in the shape the foundation's window draws: `model`, `data` and `ee_position()`."""

    def __init__(self, model) -> None:
        self.model, self.data = model, mujoco.MjData(model)
        self._ee = np.zeros(3)
        self.cube, self.lift = None, 0.0

    def show(self, seen: Picture) -> None:
        self.data.qpos[:], self.data.qvel[:] = seen.qpos, seen.qvel
        mujoco.mj_forward(self.model, self.data)
        self._ee, self.cube, self.lift = seen.ee, seen.cube, seen.lift
        self.back = seen.info.get("back")

    def ee_position(self) -> np.ndarray:
        return self._ee.copy()


class TargetDisplay(SortDisplay):
    """The sorting window with a pink frame on the tray the cube belongs in. The tray's name is the scene's, not the screen's:
    the "right" tray is at the top left of this window.

    While the cube is on the table it also shows the aim: a blue post at the point to lower the hand onto, and in the bottom
    left corner a close look from above (`aim_inset`). The gripper has one still finger, and coming down there clears the cube
    with it. Only the operator sees these; the policy's cameras do not.

    The two small views look at the gripper from either side, from slightly behind and above, and follow it: above, from
    the side of the still finger; below, from the side of the finger that opens."""

    FINGER_VIEWS = {"top": -70.0, "side": 70.0}       # azimuth for an arm pointing straight ahead; turns with the arm
    FINGER_ELEVATION, FINGER_DISTANCE = -28.0, 0.36   # any farther and the cell's posts get in the way
    PAN_X = 0.038                                     # where the arm turns, on its x axis

    def _render(self, renderer, name: str, assist: str) -> np.ndarray:
        if name in self.FINGER_VIEWS:
            ee, camera = self._env.ee_position(), self._cams[name]
            pan = math.degrees(math.atan2(ee[1], ee[0] - self.PAN_X))
            camera.azimuth = self.FINGER_VIEWS[name] + pan
            camera.elevation, camera.distance = self.FINGER_ELEVATION, self.FINGER_DISTANCE
            camera.lookat[:] = (ee[0], ee[1], max(ee[2] - 0.03, 0.04))
        return super()._render(renderer, name, assist)

    def _decorate(self, scene, assist: str) -> None:
        super()._decorate(scene, assist)
        tray = TRAYS[TRAY]
        (x, y), (hx, hy), z = tray.center_xy, tray.half_xy, tray.wall_height + 0.002
        for dx, dy, sx, sy in ((hx, 0, 0.003, hy), (-hx, 0, 0.003, hy), (0, hy, hx, 0.003), (0, -hy, hx, 0.003)):
            self._add(scene, mujoco.mjtGeom.mjGEOM_BOX, [sx, sy, 0.002], [x + dx, y + dy, z], (1.0, 0.1, 0.8, 1.0))
        back = getattr(self._env, "back", None)
        if back is not None:
            self._add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], list(back), (1.0, 0.85, 0.0, 0.8))
        cube = getattr(self._env, "cube", None)
        if cube is not None and self._env.lift < 0.01:
            aim_x, aim_y = grasp_point(cube, auto_turn=getattr(self._env, "auto_turn", False))[:2]
            self._add(scene, mujoco.mjtGeom.mjGEOM_BOX, [0.0015, 0.0015, HOVER_Z / 2], [aim_x, aim_y, HOVER_Z / 2],
                      (0.1, 0.45, 1.0, 0.8))

    def compose(self, camera_bgr, lines, assist: str = "off", banner: str = "") -> np.ndarray:
        import cv2
        window = super().compose(camera_bgr, lines, assist=assist, banner=banner)
        left, height = self._size[1], self._small_size[0]          # over the foundation's "top" and "side" labels
        for y, text in ((0, "still finger side"), (height, "open finger side")):
            window[y + 2:y + 26, left + 2:left + 160] = 0
            cv2.putText(window, text, (left + 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cube = getattr(self._env, "cube", None)
        if cube is not None and self._env.lift < 0.01:
            window[-AIM_SIZE - 4:-4, 4:4 + AIM_SIZE] = aim_inset(cube, self._env.ee_position(), getattr(self._env, "auto_turn", False))
        return window


AIM_SIZE, AIM_PIXELS_PER_M = 160, 1600          # the inset shows 5 cm to each side of the aim point


def aim_inset(cube: np.ndarray, ee: np.ndarray, auto_turn: bool = False) -> np.ndarray:
    """A close look from straight above, without the arm that hides this in the 3D views: the cube, the point to lower the
    hand onto (blue) and the hand (white, held at the edge when farther away). Up is away from the arm's base, as in the
    main view."""
    import cv2
    aim = grasp_point(cube, auto_turn=auto_turn)[:2]
    image = np.full((AIM_SIZE, AIM_SIZE, 3), 40, np.uint8)
    middle = AIM_SIZE // 2

    def pixel(xy) -> tuple[int, int]:
        dx, dy = np.asarray(xy[:2], float) - aim
        return tuple(int(v) for v in np.clip((middle - dy * AIM_PIXELS_PER_M, middle - dx * AIM_PIXELS_PER_M), 6, AIM_SIZE - 7))

    half = int(CUBE_HALF * AIM_PIXELS_PER_M)
    cx, cy = pixel(cube)
    cv2.rectangle(image, (cx - half, cy - half), (cx + half, cy + half), (30, 170, 30), -1)
    cv2.circle(image, (middle, middle), 9, (255, 130, 30), 2)
    cv2.circle(image, pixel(ee), 5, (255, 255, 255), -1)
    cv2.putText(image, "white into blue", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(image, f"hand {100 * ee[2]:.0f} cm up", (6, AIM_SIZE - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.rectangle(image, (0, 0), (AIM_SIZE - 1, AIM_SIZE - 1), (200, 200, 200), 1)
    return image


def preview(image: np.ndarray) -> np.ndarray:
    """The webcam picture padded to the preview tile's 4:3, so a wide camera is shown whole and not squeezed."""
    height, width = image.shape[:2]
    top = max(0, (width * 3 // 4 - height) // 2)
    side = max(0, (height * 4 // 3 - width) // 2)
    return np.pad(image, ((top, top), (side, side), (0, 0)))


def apply_key(key: int, state: dict, method: str) -> bool:
    """One key press on the operator's state; false means quit. T, H and N are new, the rest are the foundation's keys."""
    from teleop_il import live
    ch = chr(key).lower() if 32 < key < 127 else ""
    if ch == "t":
        if method in RESCUES and not state["take_over"]:
            state["take_over"] = state["engaged"] = True
            state["key_closed"] = state["synced"] = False        # a G pressed while watching does not close the gripper
    elif ch == "h":
        if method == "handback" and state.get("can_hand_back"):
            state["hand_back"], state["take_over"], state["engaged"] = True, False, False
    elif ch == "n":
        state["give_up"] = True
    elif ch != "r":
        return live.apply_key(key, state, None)
    return True


def can_hand_back(seen: Picture) -> bool:
    """As far as the late picture tells; the arm checks again when the key arrives."""
    return seen.driver == "operator" and seen.gripper_closed and seen.lift >= HAND_BACK_LIFT


def _lines(seen: Picture, state: dict, condition: Condition, left: float | None) -> list[str]:
    if condition.method in RESCUES and seen.driver == "policy":
        who = "takeover sent" if state["take_over"] else "POLICY drives: T takes over"
    else:
        who = "YOU drive"
    assist = seen.info.get("assist", "off")
    back = []
    if condition.method == "handback" and seen.driver == "operator":
        back = ["H: HAND BACK to the policy" if can_hand_back(seen) else "hold the cube 5 cm up, then H hands back"]
    return [who, *back, *(["first move back to the yellow ball"] if "back" in seen.info else []), f"{condition.method}, {condition.delay_ms} ms added", *([] if left is None else [f"{max(left, 0) / 60:.1f} min left"]),
            "clutch ENGAGED (SPACE releases)" if state["engaged"] else "clutch released: press SPACE",
            f"gripper {'CLOSED' if state['key_closed'] else 'open'} (G)   forward {100 * state['forward']:+.1f} cm (W/S)",
            "near the cube: G closes" if assist == "ready" else "gripper closes only near the cube",
            "grip: white dot into blue ring, then go down", "N gives up   Q quits the block"]


def _fill_screen(cv2) -> None:
    """Some desktops ignore a full-screen request for a window that is not on screen yet, so show a picture first. The
    resize keeps the window large where full screen is refused altogether."""
    cv2.imshow(WINDOW, np.zeros((720, 1280, 3), np.uint8))
    for _ in range(10):
        cv2.waitKey(30)
    cv2.resizeWindow(WINDOW, 1600, 900)
    cv2.waitKey(30)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    for _ in range(10):
        cv2.waitKey(30)


@contextmanager
def webcam_operators(model, condition: Condition, device: int = 0, size: tuple[int, int] = (1280, 960),
                     full_screen: bool = False, auto_turn: bool = False):
    """Yields `new_operator(deadline)` for `run_block`, on the webcam, the hand tracker and one window."""
    import cv2
    from teleop_il import live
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
        ok, image = camera.read()
        if ok:
            print(f"camera picture {image.shape[1]}x{image.shape[0]}", flush=True)
        view.auto_turn = auto_turn
        display = TargetDisplay(view)
        cleanup.callback(display.close)
        cleanup.callback(cv2.destroyAllWindows)
        if full_screen:                              # only how the window is shown: nothing stored comes from it
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
            _fill_screen(cv2)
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
                if seen.info.get("kept") and not state.get("synced"):    # show a cube taken over as held: one G opens
                    state["key_closed"] = state["synced"] = True         # once only: a late picture must not undo a G
                view.show(seen)
                assist = seen.info.get("assist", "off")
                banner = "SORTED!" if seen.sorted else ""
                left = None if deadline is None else deadline - now
                lines = _lines(seen, state, condition, left)
                lines[0] += f"   {now - began:.0f} s"              # the take-over rule counts from here
                cv2.imshow(WINDOW, display.compose(preview(image) if ok else None, lines,
                                                                assist=assist, banner=banner))
                state["can_hand_back"], state["hand_back"] = can_hand_back(seen), False
                if not apply_key(cv2.waitKey(1) & 0xFF, state, condition.method):
                    return None
                args = (state["engaged"], state["key_closed"], state["forward"])
                t = now - began
                frame = HandFrame(t, None, None, *args) if hand is None else live.landmarks_to_frame(t, hand, *args)
                return Command(frame, state["take_over"], state["hand_back"], state["give_up"])

            return operate

        yield new_operator


class CubeOnlyEnv(SortEnv):
    """The sorting scene with the other objects moved out of every camera's view. The green cube starts where it does in the
    full scene on the same seed. Only for `demos` pilot cells: the starting policy was trained with the objects there."""

    def reset(self, seed: int, tray: str | None = None) -> dict:
        super().reset(seed, tray)
        for i, obj in enumerate(o for o in OBJECTS if o.name != TARGET_OBJECT):
            address = self._objects[obj.name]
            self.data.qpos[address:address + 3] = [3.0 + 0.2 * i, -3.0, obj.half_size[2]]
        mujoco.mj_forward(self.model, self.data)
        return self._obs()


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
    from rll.policy_harness import HarnessError, parse_policy
    from rll.sort_harness import CHECKPOINT_KINDS, _need_both_cameras, server_command
    if condition.method in RESCUES:
        if not args.policy:
            raise ValueError("a rescue block needs --policy, for example lerobot:CHECKPOINT_DIR")
        try:
            kind, rest = parse_policy(args.policy)
        except HarnessError as error:
            raise ValueError(str(error)) from None
        if kind not in (*CHECKPOINT_KINDS, "pipe"):
            raise ValueError(f"--policy must be a trained policy, not {args.policy!r}")
    cube_only = getattr(args, "cube_only", False)
    env, policy = CubeOnlyEnv() if cube_only else SortEnv(), None
    env.auto_turn = args.auto_turn
    try:
        if condition.method in RESCUES:                          # load and warm up before the clock starts
            policy = PipePolicy(server_command(kind, rest, {}))
            policy.reset(seeds[0])
            try:
                _need_both_cameras(policy.last_reply.get("cameras"))
            except HarnessError as error:
                raise ValueError(str(error)) from None
            policy({**env.reset(seeds[0], tray=TRAY), "images": {c: env.render(c) for c in CAMERAS}, "sentence": SENTENCE})
        record = {**record, "full_screen": args.full_screen, "cube_only": cube_only, "auto_turn": args.auto_turn, "policy": args.policy if policy is not None else None,
                  "command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.takeover", *argv]}
        with ExitStack() as stack:
            if args.dry_run:
                steps = 40 if condition.method in RESCUES else None

                def new_operator(deadline):
                    return ScriptedOperator(steps, deadline, auto_turn=args.auto_turn, hand_back=condition.method == "handback")
                options = {"source": "synthetic", "wait": lambda seconds: None}
            else:
                new_operator, options = stack.enter_context(
                    webcam_operators(env.model, condition, args.camera_device, args.camera_size, args.full_screen, args.auto_turn)), {}
            folder = new_run_folder(args.runs_dir, f"{name}-dry-run" if args.dry_run else name)
            print(f"recording {condition.name} to {folder}", flush=True)
            result = run_block(env, condition, seeds, new_operator, policy, folder, record=record, **limits, **options)
    finally:
        if policy is not None:
            policy.close()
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
    sub.add_parser("plan", help="print the blocks in order")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--policy", default=None, help="the starting policy of a takeovers block, e.g. lerobot:CHECKPOINT_DIR")
    shared.add_argument("--runs-dir", type=Path, default=Path("runs"))
    shared.add_argument("--camera-device", type=int, default=0, help="webcam number, /dev/videoN")
    shared.add_argument("--camera-size", default="1280x960")
    shared.add_argument("--full-screen", action="store_true", help="show the operator window on the whole screen")
    shared.add_argument("--auto-turn", action="store_true", help="the wrist keeps the fingers square to the cube by itself")
    shared.add_argument("--dry-run", action="store_true", help="a scripted operator instead of the webcam; never study data")
    record = sub.add_parser("record", parents=[shared], help="record one block of the plan")
    record.add_argument("--block", type=int, required=True)
    record.add_argument("--minutes", type=float, default=None, help="dry runs only: a shorter block")
    pilot = sub.add_parser("pilot", parents=[shared], help="record attempts on the pilot seeds")
    pilot.add_argument("--method", choices=METHODS, required=True)
    pilot.add_argument("--delay-ms", type=int, choices=ROUND_TRIPS_MS, required=True)
    pilot.add_argument("--attempts", type=int, default=PILOT_ATTEMPTS)
    pilot.add_argument("--recheck", type=int, choices=range(1, len(RECHECK_DELAYS) + 1), default=None,
                       help="one of the four sets of the second reading of gate 2")
    pilot.add_argument("--cube-only", action="store_true", help="show no other objects than the green cube (demos only)")
    pilot.add_argument("--rescues", type=int, default=None, help="go on until you have taken over this often (0 ms only)")
    pilot.add_argument("--practice", action="store_true", help="warm-up on other seeds, not read by the pilot gates")
    try:
        args = parser.parse_args(argv)
        if args.command == "plan":
            for block in (*plan(), *extra_plan()):
                print(f"block {block.number:2d}  round {block.round}  {block.condition.name:14s} seeds {block.seeds[0]}-{block.seeds[-1]}")
            return 0
        args.camera_size = _size(args.camera_size)
        if args.command == "pilot":
            if not 1 <= args.attempts <= PILOT_ATTEMPTS:
                raise ValueError(f"--attempts is 1 to {PILOT_ATTEMPTS}")
            condition = Condition(args.method, args.delay_ms)
            if args.cube_only and args.method != "demos":
                raise ValueError("--cube-only is for demos: the starting policy was trained with the other objects there")
            # Each pilot cell has its own ten layouts, so a later cell is not rehearsed; practice has the block's last ten.
            if args.rescues is not None and not args.practice:
                if args.method not in RESCUES or args.delay_ms or args.rescues < 1 or args.recheck is not None:
                    raise ValueError("--rescues is a positive number, for takeovers or handback at --delay-ms 0")
                half = len(DELAY_RESCUE_PILOT_SEEDS) // 2
                first = half * RESCUES.index(args.method)
                return _run(args, argv, condition, DELAY_RESCUE_PILOT_SEEDS[first:first + half], f"rescue-pilot-{args.method}",
                            {"rescues": args.rescues}, {"block": None, "round": None})
            if args.method == "handback" and not args.practice:
                raise ValueError("handback needs --rescues N or --practice")
            cell = len(DELAY_PILOT_SEEDS) // PILOT_ATTEMPTS - 1 if args.practice else PILOT_CELLS.index(condition)
            seeds = DELAY_PILOT_SEEDS[cell * PILOT_ATTEMPTS:(cell + 1) * PILOT_ATTEMPTS]
            name = "delay-practice" if args.practice else "delay-pilot"
            record = {"block": None, "round": None}
            if args.recheck is not None:
                delay = RECHECK_DELAYS[args.recheck - 1]
                if args.practice or args.attempts != PILOT_ATTEMPTS or (args.method, args.delay_ms) != ("demos", delay):
                    raise ValueError(f"set {args.recheck} is {PILOT_ATTEMPTS} attempts with --method demos --delay-ms {delay}")
                first = RECHECK_CELLS[args.recheck - 1] * PILOT_ATTEMPTS
                seeds, name = DELAY_PILOT_SEEDS[first:first + PILOT_ATTEMPTS], f"delay-recheck-{args.recheck}"
                record["recheck"] = args.recheck
            return _run(args, argv, condition, seeds, name, {"attempts": args.attempts}, record)
        blocks = {b.number: b for b in (*plan(), *extra_plan())}
        if args.block not in blocks:
            raise ValueError(f"--block is 1 to {len(blocks)}")
        if args.minutes is not None and not (args.dry_run and math.isfinite(args.minutes) and args.minutes > 0):
            raise ValueError("--minutes is for dry runs only, and positive: every counted block has the same length")
        block = blocks[args.block]
        args.auto_turn = args.full_screen = True          # fixed for every block (docs/BARS.md)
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
