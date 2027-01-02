"""The delay study's recording side: the link, the handover, stored episodes, blocks, and the readings of the bars."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from teleop_il.dataset import DatasetWriter, read_dataset
from teleop_il.evaluation import wilson_interval
from teleop_il.teleop import HandFrame

from rll import (
    seeds,
    sort_harness,
    takeover,
    takeover_data,
    takeover_report,
    task_sentences,
)
from rll.delay_link import DelayLine, one_way_steps
from rll.sort_expert import SortExpert, grasp_point
from rll.sort_harness import SEED_BLOCKS, _confusion
from rll.sort_scene import SortEnv, sentence_for
from rll.sort_teleop import SortAssist, SortTeleop
from rll.takeover import (
    HAND_CONFIG,
    TRAY,
    Command,
    Condition,
    ScriptedOperator,
    TimeLog,
    run_attempt,
    run_block,
)

SEED = seeds.DELAY_PILOT_SEEDS[0]


@pytest.fixture(scope="module")
def env():
    return SortEnv()


class Stuck:
    """A policy that follows the expert for `steps` steps, then stops moving: it always needs a takeover."""

    def __init__(self, steps: int) -> None:
        self._expert, self._limit = SortExpert(), steps

    def reset(self) -> None:
        self._expert.reset()
        self._step, self._last = 0, None

    def __call__(self, obs):
        if self._step < self._limit:
            self._last = self._expert(obs)
        self._step += 1
        return self._last


# ---- the link ------------------------------------------------------------------------------------------------------------

def test_a_round_trip_is_split_into_whole_steps_and_anything_else_is_refused():
    assert [one_way_steps(ms) for ms in (0, 200, 400)] == [0, 2, 4]
    for bad in (50, 150, 210, -100):
        with pytest.raises(ValueError):
            one_way_steps(bad)


def test_a_delay_line_returns_items_late_in_order_and_zero_steps_is_the_item_itself():
    line = DelayLine(2, before="start")
    assert [line.push(i) for i in range(5)] == ["start", "start", 0, 1, 2]
    direct = DelayLine(0)
    assert [direct.push(i) for i in range(3)] == [0, 1, 2]


def _hand(step: int) -> HandFrame:
    image = np.full((21, 3), 0.5)
    image[:, 0] += 0.002 * step
    return HandFrame(step * 0.05, image, None, True, step > 30, 0.001 * step)


@pytest.mark.parametrize("delay_ms", [0, 200, 400])
def test_picture_and_command_are_each_late_by_half_the_round_trip(env, delay_ms):
    seen = []

    def operator(picture):
        seen.append(picture)
        return Command(_hand(len(seen) - 1)) if len(seen) <= 60 else None

    attempt = run_attempt(env, SEED, Condition("demos", delay_ms), operator, None, TimeLog())
    late = delay_ms // 100
    assert attempt.outcome == "cut off" and attempt.takeover_step == late       # the first command arrives after `late` steps
    # The same commands, `late` steps later, on a bare sorting loop: the arm must do exactly the same.
    env.reset(SEED, tray=TRAY)
    teleop, gate, path = SortTeleop(HAND_CONFIG), SortAssist(), []
    for step in range(60):
        path.append(env.data.qpos.copy())
        action = env.data.ctrl.copy()
        if step >= late:
            action = gate.update(teleop.update(_hand(step - late)), ee=env.ee_position(), cube=env.cube_position()).joint_targets
        env.step(action)
    for step in range(late, 60):
        np.testing.assert_array_equal(seen[step].qpos, path[step - late])       # and the picture shows it `late` steps later


# ---- the handover --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("after", [20, 170])                                      # approaching; carrying the cube
def test_the_arm_does_not_jump_at_a_takeover_and_a_held_cube_stays_held(env, after):
    targets = []
    real = env.step

    def spy(action):
        targets.append(np.array(action))
        return real(action)

    env.step = spy
    try:
        still = HandFrame(0.0, np.full((21, 3), 0.5), None, True, False, 0.0)
        count = iter(range(after + 40))

        def operator(picture):
            step = next(count, None)
            return None if step is None else Command(replace(still, t=step * 0.05), take_over=step >= after)

        run_attempt(env, SEED, Condition("takeovers", 0), operator, Stuck(after), TimeLog())
    finally:
        del env.step
    jump = np.abs(targets[after][:5] - targets[after - 1][:5]).max()
    assert jump < 0.02                                                           # rad; the hand is still
    if after == 170:
        assert env.lift_height() > 0.03 and targets[-1][5] == pytest.approx(takeover.GRIPPER_CLOSED)


def test_taking_over_outside_the_hand_box_does_not_pull_the_arm_into_it(env):
    env.reset(SEED, tray=TRAY)
    joints = env.data.ctrl.copy()
    joints[1:3] += (-0.2, 0.7)                                                   # lower than the box
    teleop = takeover.TrayTeleop(HAND_CONFIG)
    teleop.resume_from(joints)
    start = teleop._target.copy()
    assert start[2] < HAND_CONFIG.low[2]
    for step in range(5):
        out = teleop.update(HandFrame(step * 0.05, np.full((21, 3), 0.5), None, True))
    np.testing.assert_allclose(out.info["target"], start, atol=1e-6)


def test_a_cube_taken_over_is_released_only_after_the_operators_own_grip_opens(env):
    env.reset(SEED, tray=TRAY)
    joints = env.data.ctrl.copy()
    joints[5] = takeover.GRIPPER_CLOSED
    control = takeover.OperatorControl(env)
    control.take_over(joints)
    keys = [False, False, True, False]                                    # G not pressed yet, pressed, pressed again
    gripper = [control.update(HandFrame(i * 0.05, np.full((21, 3), 0.5), None, True, key)).joint_targets[5]
               for i, key in enumerate(keys)]
    assert gripper == pytest.approx([takeover.GRIPPER_CLOSED] * 3 + [takeover.GRIPPER_OPEN])


def test_after_a_takeover_the_start_position_is_asked_for_until_the_arm_is_back_there(env):
    env.reset(takeover.DELAY_PILOT_SEEDS[0], tray=takeover.TRAY)
    control = takeover.OperatorControl(env)
    control.start_here()
    home = env.ee_position().copy()
    assert control.moved_back is None
    away = env.data.ctrl.copy()
    away[0] += 0.5
    for _ in range(40):
        env.step(away)
    control.take_over(env.data.ctrl.copy())
    idle = HandFrame(0.0, None, None, False, False, 0.0)
    assert np.allclose(control.update(idle).info["back"], home) and control.moved_back is False
    start = env.data.ctrl.copy()
    start[0] -= 0.5
    for _ in range(60):
        env.step(start)
    assert "back" not in control.update(idle).info and control.moved_back is True


def test_the_aim_inset_shows_the_hand_on_the_ring_when_it_is_above_the_grasp_point():
    cube = np.array([0.25, -0.12, 0.024])
    aim, middle = grasp_point(cube), takeover.AIM_SIZE // 2
    np.testing.assert_array_equal(takeover.aim_inset(cube, aim)[middle, middle], (255, 255, 255))
    off = takeover.aim_inset(cube, aim + np.array([0.0, 0.03, 0.0]))          # 3 cm to the arm's left: left on screen
    np.testing.assert_array_equal(off[middle, middle - 48], (255, 255, 255))
    assert not np.array_equal(off[middle, middle], (255, 255, 255))


def test_the_preview_keeps_the_shape_of_a_wide_camera():
    assert takeover.preview(np.zeros((1080, 1920, 3), np.uint8)).shape == (1440, 1920, 3)
    assert takeover.preview(np.zeros((960, 1280, 3), np.uint8)).shape == (960, 1280, 3)


# ---- attempts and what is stored -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("condition", takeover.PILOT_CELLS, ids=lambda c: c.name)
def test_a_stored_episode_is_the_operators_part_only_and_replays(env, condition):
    takeovers, late = condition.method == "takeovers", condition.delay_ms // 100
    attempt = run_attempt(env, SEED, condition, ScriptedOperator(40 if takeovers else None), Stuck(20), TimeLog())
    assert attempt.outcome == "sorted"
    episode = attempt.episode
    assert attempt.takeover_step == (40 + late if takeovers else late)
    assert episode.steps == attempt.steps - attempt.takeover_step
    assert episode.time[0] == 0 and episode.initial_state["time"] == 0 and not episode.initial_state["succeeded"]
    np.testing.assert_array_equal(episode.qpos[0], episode.initial_state["qpos"])
    assert takeover_data.replays(SortEnv(), episode)
    assert not takeover_data.replays(SortEnv(), replace(episode, joint_targets=episode.joint_targets[:-30]))


def test_a_policy_that_sorts_the_cube_alone_stores_nothing_and_counts_as_watching(env):
    log = TimeLog()
    attempt = run_attempt(env, SEED, Condition("takeovers", 200), ScriptedOperator(10_000), SortExpert(), log)
    assert attempt.outcome == "policy alone" and attempt.episode is None
    assert log.seconds["driving"] == 0 and log.seconds["watching"] > 0


def test_giving_up_travels_with_the_command_delay(env):
    still = HandFrame(0.0, None, None, False)
    count = iter(range(100))
    attempt = run_attempt(env, SEED, Condition("demos", 400), lambda seen: Command(still, give_up=next(count) >= 10), None, TimeLog())
    assert (attempt.outcome, attempt.steps, attempt.episode) == ("gave up", 14, None)


def test_the_operator_gets_the_full_time_limit_after_a_late_takeover(env):
    still, count = HandFrame(0.0, None, None, False), iter(range(1000))
    attempt = run_attempt(env, SEED, Condition("takeovers", 0), lambda seen: Command(still, take_over=next(count) >= 50), Stuck(1),
                          TimeLog(), max_steps=60)
    assert (attempt.outcome, attempt.steps, attempt.takeover_step) == ("time limit", 110, 50)


# ---- blocks --------------------------------------------------------------------------------------------------------------

class FakeClock:
    """Each reading by the time log or an operator moves the clock a little; a pause moves it by its length."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.025
        return self.now

    def wait(self, seconds: float) -> None:
        self.now += seconds


def _block(env, folder, condition, seconds, record=None, seeds_=seeds.DELAY_OPERATOR_SEEDS[:20]):
    clock = FakeClock()
    folder.mkdir(parents=True)
    after = 20 if condition.method in takeover.RESCUES else None
    back = condition.method == "handback"
    result = run_block(env, condition, seeds_, lambda deadline: ScriptedOperator(after, deadline, clock, hand_back=back),
                       Stuck(1 if back else 10), folder,          # after a hand-back the arm holds until the operator is back
                       seconds=seconds, clock=clock, wait=clock.wait, record=record)
    return result


def test_a_block_ends_at_its_time_drops_the_cut_attempt_and_its_time_log_adds_up(env, tmp_path):
    result = _block(env, tmp_path / "b", Condition("takeovers", 200), 46)
    assert result["complete"] and 46 <= result["seconds"] < 46 + takeover.RESET_SECONDS + 1
    assert sum(result["time_log_seconds"].values()) == pytest.approx(result["seconds"])
    assert all(result["time_log_seconds"][phase] > 0 for phase in takeover.PHASES)
    outcomes = [a["outcome"] for a in result["attempts"]]
    assert outcomes[-1] == "cut off" and set(outcomes[:-1]) == {"sorted"}
    data = read_dataset(tmp_path / "b" / "dataset")
    assert len(data.episodes) == result["stored"] == len(outcomes) - 1
    assert json.loads((tmp_path / "b" / "block.json").read_text()) == json.loads(json.dumps(result))
    assert takeover_data.check(tmp_path / "b") == (len(data.episodes), [])


def test_a_crash_keeps_the_stored_episodes_and_marks_the_block_incomplete(env, tmp_path):
    made = []

    def new_operator(deadline):
        made.append(1)
        if len(made) == 2:
            raise KeyboardInterrupt
        return ScriptedOperator()

    with pytest.raises(KeyboardInterrupt):
        run_block(env, Condition("demos", 0), seeds.DELAY_PILOT_SEEDS[:3], new_operator, None, tmp_path, wait=lambda s: None)
    assert len(read_dataset(tmp_path / "dataset").episodes) == 1
    assert json.loads((tmp_path / "block.json").read_text())["complete"] is False


def test_the_plan_is_fixed_balanced_and_gives_every_condition_the_same_layouts():
    blocks = takeover.plan()
    assert blocks == takeover.plan() and [b.number for b in blocks] == [1, 2, 3, 4]
    assert [b.condition.name for b in blocks] == ["takeovers-0", "handback-0", "handback-0", "takeovers-0"]
    for round_ in (1, 2):
        mine = [b for b in blocks if b.round == round_]
        assert {b.condition for b in mine} == set(takeover.CONDITIONS) and len({b.seeds for b in mine}) == 1
    assert len({s for b in blocks for s in b.seeds}) == 400
    extra = takeover.extra_plan()
    assert [(b.number, b.round, b.condition.name) for b in extra] == [(5, 3, "handback-0"), (6, 3, "takeovers-0")]
    assert extra[0].seeds == extra[1].seeds and len(extra[0].seeds) == 200
    assert not set(extra[0].seeds) & {s for b in blocks for s in b.seeds}


def test_the_delay_blocks_of_seeds_share_nothing_with_any_other_block():
    from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS
    mine = ("DELAY_OPERATOR_SEEDS", "DELAY_PILOT_SEEDS", "DELAY_DEV_SEEDS")
    blocks = {k: set(v) for k, v in vars(seeds).items() if k.isupper()}
    blocks.update(FOUNDATION_TRAINING=set(range(2_000)), FOUNDATION_DEV=set(DEV_SEEDS), FOUNDATION_HELD_OUT=set(HELD_OUT_SEEDS))
    for name in mine:
        for other, values in blocks.items():
            assert other == name or blocks[name].isdisjoint(values), (name, other)


# ---- command line --------------------------------------------------------------------------------------------------------

def test_dry_run_command_writes_a_synthetic_block_that_the_study_does_not_count(tmp_path, capsys, monkeypatch):
    class Still:
        def __init__(self, command):
            self.last_reply = {}

        def reset(self, seed):
            pass

        def close(self):
            pass

        def __call__(self, obs):
            return np.zeros(6)

    monkeypatch.setattr(takeover, "PipePolicy", Still)
    monkeypatch.setattr(sort_harness, "_need_both_cameras", lambda cameras: None)
    argv = ["record", "--block", "2", "--dry-run", "--minutes", "0.03", "--policy", "pipe:none", "--runs-dir", str(tmp_path)]
    assert takeover.main(argv) == 0
    (folder,) = tmp_path.iterdir()
    data = json.loads((folder / "block.json").read_text())
    assert (data["condition"], data["source"], data["round"]) == ("handback-0", "synthetic", 1)
    assert data["auto_turn"] and data["full_screen"]                        # fixed for every block
    assert takeover.recorded_blocks(tmp_path) == {}


@pytest.mark.parametrize("argv, message", [
    (["record", "--block", "7"], "--block is 1 to 6"),
    (["record", "--block", "2"], "the order is fixed: block 1 comes first"),
    (["record", "--block", "1"], "needs --policy"),
    (["record", "--block", "1", "--minutes", "5"], "dry runs only"),
    (["pilot", "--method", "demos", "--delay-ms", "0", "--attempts", "30"], "--attempts is 1 to 10"),
    (["pilot", "--method", "demos", "--delay-ms", "100"], "invalid choice"),
])
def test_bad_commands_fail_in_one_line_and_write_nothing(tmp_path, capsys, argv, message):
    assert takeover.main([*argv, "--runs-dir", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("FAIL: ") and message in error and len(error.splitlines()) == 1
    assert not list(tmp_path.iterdir())


def test_takeover_and_give_up_keys_and_the_foundations_keys():
    state = {"engaged": False, "key_closed": False, "forward": 0.0, "take_over": False, "give_up": False}
    assert takeover.apply_key(ord("t"), state, "takeovers") and state["take_over"] and state["engaged"]
    assert takeover.apply_key(ord("G"), state, "takeovers") and state["key_closed"]
    assert takeover.apply_key(ord("n"), state, "takeovers") and state["give_up"]
    assert takeover.apply_key(255, state, "demos") and not takeover.apply_key(ord("q"), state, "demos")
    fresh = {**state, "take_over": True, "engaged": False}
    assert takeover.apply_key(ord("t"), fresh, "demos") and not fresh["engaged"]    # T does nothing in a demonstration


def test_the_window_draws_the_late_picture_not_the_arm_as_it_is_now(env):
    env.reset(SEED, tray=TRAY)
    old = takeover._picture(env, "nobody", {})
    for _ in range(20):
        env.step(env.data.ctrl + 0.3)
    view = takeover.PictureView(env.model)
    view.show(old)
    np.testing.assert_array_equal(view.data.qpos, old.qpos)
    assert not np.allclose(view.ee_position(), env.ee_position())


def test_the_webcam_window_drives_a_takeover_with_the_keys(env, tmp_path, monkeypatch):
    """The real window code with a stand-in camera, tracker and screen: T at step 10, N at step 30."""
    import cv2
    from teleop_il import live

    keys, shown, late = iter([255] * 10 + [ord("t")] + [255] * 19 + [ord("n")] + [255] * 20), [], []

    class Camera:
        def __init__(self, *args, **kwargs):
            pass

        def read(self):
            return True, np.zeros((48, 64, 3), np.uint8)

        def close(self):
            pass

    class Tracker(Camera):
        def detect(self, image, ms):
            late.append(ms)
            return type("Result", (), {"hand_landmarks": [], "hand_world_landmarks": []})

    monkeypatch.setattr(live, "Camera", Camera)
    monkeypatch.setattr(live, "HandTracker", Tracker)
    monkeypatch.setattr(cv2, "imshow", lambda name, image: shown.append(image), raising=False)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys), raising=False)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None, raising=False)
    condition, log = Condition("takeovers", 200), TimeLog()
    with takeover.webcam_operators(env.model, condition) as new_operator:
        attempt = run_attempt(env, SEED, condition, new_operator(None), Stuck(5), log)
    assert (attempt.outcome, attempt.takeover_step, attempt.steps) == ("gave up", 12, 32)
    assert len(shown) == 33 and shown[0].shape == (480, 1280, 3) and late == sorted(set(late))
    assert not np.array_equal(shown[0], shown[20])


def _scripted_run(env, folder, episodes):
    """A small run in the shape of `rll.sort_demos`: a dataset and the sentence of every episode."""
    writer, labels = DatasetWriter(folder / "dataset"), []
    for index, (seed, tray) in enumerate(episodes):
        obs, expert, rows = env.reset(seed, tray=tray), SortExpert(), []
        start = takeover._start_state(env)
        while not env.success():
            action = expert(obs)
            rows.append((env.data.qpos.copy(), env.data.qvel.copy(), action, env.cube_pose(), False, False))
            obs = env.step(action)
        writer.add(takeover._episode(seed, start, rows, False, 0, "expert"))
        labels.append({"file": f"episode_{index:05d}.npz", "seed": seed, "sentence": sentence_for(tray)})
    writer.close({"task": "sort"})
    (folder / "tasks.json").write_text(json.dumps({"episodes": labels}))


# ---- one dataset per condition -------------------------------------------------------------------------------------------

def test_build_merges_the_two_blocks_of_each_method_after_the_starting_demos(env, tmp_path):
    _scripted_run(env, tmp_path / "start", [(5_100, "left"), (5_101, "right")])
    runs = tmp_path / "runs"
    blocks = takeover.plan()
    for b in blocks[:-1]:
        _block(env, runs / f"s-delay-block-{b.number:02d}", b.condition, 200, {"block": b.number, "round": b.round}, b.seeds)
    with pytest.raises(ValueError, match="first block 4"):
        takeover_data.build(tmp_path / "start", runs)
    b = blocks[-1]
    _block(env, runs / f"s-delay-block-{b.number:02d}", b.condition, 200, {"block": b.number, "round": b.round}, b.seeds)
    out = takeover_data.build(tmp_path / "start", runs)
    record = json.loads((out / "datasets.json").read_text())
    for condition in takeover.CONDITIONS:
        data = read_dataset(out / condition.name / "dataset")
        assert (data.episodes[0].source, data.episodes[0].seed) == ("expert", 5_101)     # the left-tray one is left out
        assert len(data.episodes) == 1 + record["conditions"][condition.name]["operator_episodes"] >= 4
        rounds = [(e.seed - 8_200) // 200 for e in data.episodes[1:]]
        assert rounds == sorted(rounds) and set(rounds) == {0, 1}
    assert "extra pair" not in takeover_report.work_report(runs)
    for b in takeover.extra_plan():
        _block(env, runs / f"s-delay-block-{b.number:02d}", b.condition, 200, {"block": b.number, "round": b.round}, b.seeds)
    report = takeover_report.work_report(runs)
    assert "extra pair" in report and report.count("H was pressed in") == 2
    again = json.loads((takeover_data.build(tmp_path / "start", runs) / "datasets.json").read_text())   # the extra pair stays out
    assert {n: c["operator_episodes"] for n, c in again["conditions"].items()} == {n: c["operator_episodes"] for n, c in record["conditions"].items()}
    wanted = record["conditions"]["handback-0"]["operator_episodes"]
    clean = takeover_data.clean_handback(out, runs)
    mine = read_dataset(clean / "handback-0" / "dataset").episodes[1:]
    assert len(mine) == wanted and (clean / "takeovers-0" / "dataset" / "manifest.json").is_file()
    assert {(e.seed - 8_200) // 200 for e in mine} <= {0, 1, 2}
    labels = takeover_data.label(clean / "handback-0" / "dataset", tmp_path / "labels-clean")
    assert task_sentences.check(labels / "tasks.json") == 0
    for name in ("takeovers-0", "handback-0"):          # handed-back parts end with the cube held, and are labelled too
        labels = takeover_data.label(out / name / "dataset", tmp_path / "labels")
        assert task_sentences.check(labels / "tasks.json") == 0            # what the export checks first
    with pytest.raises(ValueError, match="do not end in the right tray"):
        takeover_data.label(tmp_path / "start" / "dataset", tmp_path / "labels")


# ---- reading the bars ----------------------------------------------------------------------------------------------------

def _scores(p: dict[str, float], rng, spread=0.03):
    """Made-up results: 5 runs x 200 layouts per method with the given success rates."""
    return {c.name: rng.random((5, 200)) < np.clip(p[c.method] + rng.normal(0, spread, (5, 1)), 0, 1) for c in takeover.CONDITIONS}


def test_the_not_worse_bar_passes_equal_methods_and_refuses_a_large_loss():
    rng = np.random.default_rng(0)
    equal = [takeover_report.learning_report(_scores({"takeovers": 0.6, "handback": 0.6}, rng), i)[1] for i in range(100)]
    assert np.mean([r["met"] for r in equal]) > 0.75             # it passes about 8 in 10
    worse = [takeover_report.learning_report(_scores({"takeovers": 0.6, "handback": 0.5}, rng), i)[1] for i in range(100)]
    assert np.mean([r["met"] for r in worse]) < 0.05


def _attempt(method, outcome, driving):
    return {"method": method, "outcome": outcome, "parts": [{}], "seconds": {"driving": driving, "waiting": 0.0}}


def test_work_per_sorted_rescue_counts_failed_rescues_and_not_cut_ones():
    attempts = [_attempt("takeovers", "sorted", 16.0)] * 9 + [_attempt("takeovers", "time limit", 36.0),
                _attempt("takeovers", "cut off", 99.0)] + [_attempt("handback", "sorted", 10.0)] * 10
    r = takeover_report.work_of(attempts)
    assert r["seconds_per_sorted_rescue"] == {"takeovers": 20.0, "handback": 10.0} and r["met"]
    assert r["rescues"]["takeovers"] == 10
    with pytest.raises(takeover_report.ReportError, match="no sorted rescue"):
        takeover_report.work_of(attempts[-10:])


def test_the_work_command_needs_all_blocks(tmp_path, capsys):
    assert takeover_report.main(["work", "--runs-dir", str(tmp_path)]) == 1
    assert "block 1 is not recorded yet" in capsys.readouterr().out


def _result(run, block="delay-dev") -> dict:
    """A `rll.sort_harness` result with the given success per layout."""
    layouts = [int(x) for x in SEED_BLOCKS[block]]
    won = [bool(x) for x in run]
    row = {"tray": TRAY, "sentence": sentence_for(TRAY), "n": len(won), "successes": sum(won),
           "ci": list(wilson_interval(sum(won), len(won))), "latency_ms": {"p50": 1.0, "p95": 2.0},
           "null": {"n": len(won), "do_nothing": 0, "random": 0},
           "episodes": [{"seed": s, "success": w, "ended": TRAY if w else "none"} for s, w in zip(layouts, won, strict=True)]}
    return {"task": "sort", "policy": "pipe:server", "seed_block": block, "seeds": layouts, "checkpoint": None, "trial": None,
            "max_steps": takeover.MAX_STEPS, "camera_map": {"a": "front", "b": "wrist"}, "trays": [row],
            "confusion": _confusion([row]), "null_problems": [], "passed": True}


def _write_scores(folder, scores):
    for name, runs in scores.items():
        for seed, run in enumerate(runs):
            path = folder / f"{name}-seed{seed}"
            path.mkdir(parents=True)
            (path / "result.json").write_text(json.dumps(_result(run)))


@pytest.mark.parametrize("change", [{"max_steps": 400}, {"seed_block": "dev"}, {"camera_map": {"a": "front"}}, {"passed": False}])
def test_a_score_made_another_way_is_refused(tmp_path, change):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(_result(np.ones(200, bool))))
    assert takeover_report.read_score(path).sum() == 200
    path.write_text(json.dumps({**_result(np.ones(200, bool)), **change}))
    with pytest.raises(takeover_report.ReportError):
        takeover_report.read_score(path)


def test_learning_command_reads_the_kaggle_folder_and_refuses_a_missing_run(tmp_path, capsys):
    _write_scores(tmp_path, _scores({"takeovers": 0.6, "handback": 0.65}, np.random.default_rng(2)))
    assert takeover_report.main(["learning", str(tmp_path)]) == 0
    assert "BAR MET" in capsys.readouterr().out
    (tmp_path / "handback-0-seed3" / "result.json").unlink()
    assert takeover_report.main(["learning", str(tmp_path)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def _pilot(outcomes: list[tuple[str, int]]) -> dict:
    return {"attempts": [{"outcome": o, "steps": s} for o, s in outcomes]}


def test_pilot_gates_follow_the_written_bars():
    good = {"demos-0": _pilot([("sorted", 200)] * 4 + [("time limit", 800)] * 6),
            "demos-400": _pilot([("sorted", 250)] * 4 + [("time limit", 800)] * 6),
            "takeovers-0": _pilot([("policy alone", 200)] * 4 + [("sorted", 300)] * 3 + [("gave up", 90)] * 3)}

    def gates(cells, start=55):
        return [ok for ok, _ in takeover_report.pilot_gates(cells, start, 100)]

    assert gates(good) == [True] * 4
    assert gates({**good, "demos-400": _pilot([("sorted", 249)] * 4 + [("time limit", 800)] * 6)}) == [True, False, True, True]
    one_lost = {**good, "takeovers-0": _pilot([("policy alone", 200)] * 4 + [("sorted", 300)] * 2 + [("gave up", 90)] * 4)}
    assert gates(one_lost, 71) == [True, True, False, False]
    assert gates({**good, "demos-0": _pilot([("sorted", 200)] * 3 + [("time limit", 800)] * 7)})[0] is False
    assert gates({**good, "demos-400": _pilot([("time limit", 800)] * 10)}, 30)[1]   # no success at all is "fewer", not an error


def test_the_second_reading_of_gate_two_replaces_the_first_and_needs_all_four_sets():
    cells = {"demos-0": _pilot([("sorted", 200)] * 9 + [("time limit", 800)]),
             "demos-400": _pilot([("sorted", 200)] * 7 + [("time limit", 800)] * 3),
             "takeovers-0": _pilot([("policy alone", 200)] * 5 + [("sorted", 300)] * 5)}
    assert [ok for ok, _ in takeover_report.pilot_gates(cells, 55, 100)] == [True, False, True, True]
    for number, delay in enumerate(takeover.RECHECK_DELAYS, start=1):
        won = 7 if delay else 10
        cells[f"recheck-{number}"] = _pilot([("sorted", 200)] * won + [("time limit", 800)] * (10 - won))
    assert [ok for ok, _ in takeover_report.pilot_gates(cells, 55, 100)] == [True, True, True, True]


def test_a_recheck_set_takes_only_its_own_delay(tmp_path, capsys):
    argv = ["pilot", "--method", "demos", "--delay-ms", "0", "--recheck", "1", "--runs-dir", str(tmp_path)]
    assert takeover.main(argv) == 1
    assert "set 1 is 10 attempts with --method demos --delay-ms 400" in capsys.readouterr().err
    used = {takeover.PILOT_CELLS.index(Condition(m, d)) for m, d in (("demos", 0), ("demos", 400), ("takeovers", 0))}
    assert not set(takeover.RECHECK_CELLS) & (used | {9})


def test_cube_only_keeps_the_cube_and_is_refused_for_takeovers(tmp_path, capsys):
    full, bare = takeover.SortEnv(), takeover.CubeOnlyEnv()
    full.reset(8840, tray="right")
    bare.reset(8840, tray="right")
    np.testing.assert_array_equal(bare.object_pose("green cube"), full.object_pose("green cube"))
    assert all(bare.object_pose(name)[1] == -3.0 for name in ("red cube", "yellow cylinder", "orange cup", "blue block"))
    code = takeover.main(["pilot", "--method", "takeovers", "--delay-ms", "0", "--cube-only", "--dry-run", "--runs-dir", str(tmp_path)])
    assert code == 1 and "--cube-only is for demos" in capsys.readouterr().err


def test_auto_turn_keeps_the_fingers_square_to_the_cube_and_does_not_jerk():
    arm = takeover.AutoTurnArmController()
    goal = grasp_point([0.2, -0.155, 0.0], auto_turn=True)
    start, last, biggest = arm.position(), arm.home_joints, 0.0
    for i in range(80):
        joints = arm.track(start + (goal - start) * min(i / 50, 1))
        biggest, last = max(biggest, abs(joints[4] - last[4])), joints
    turned = arm._cfg.get_transform_frame_to_world("gripperframe", "site").rotation().as_matrix() @ arm._home_rotation.T
    assert np.degrees(np.arctan2(turned[1, 0], turned[0, 0])) == pytest.approx(-90, abs=3)
    assert np.linalg.norm(arm.position() - goal) < 0.003
    assert np.degrees(biggest) < 12


@pytest.mark.parametrize("delay_ms", [0, 400])
def test_hand_back_returns_the_arm_to_a_reset_policy_and_a_second_rescue_is_stored_too(tmp_path, delay_ms):
    env, resets = SortEnv(), []

    class Hold:
        """Keeps the arm where it is, also with the cube in its gripper."""
        def reset(self):
            resets.append(1)

        def __call__(self, obs):
            return env.data.ctrl.copy()
    result = takeover.run_block(env, Condition("handback", delay_ms), [SEED], lambda deadline: takeover.ScriptedOperator(
        40, hand_back=True), Hold(), tmp_path / "b", rescues=1, source="synthetic", wait=lambda s: None)
    (attempt,) = result["attempts"]
    first, second = attempt["parts"]
    assert (attempt["outcome"], len(resets), result["stored"], attempt["takeovers"]) == ("sorted", 2, 2, 2)
    assert (first["end"], second["end"]) == ("handed back", "sorted")
    assert second["takeover_step"] >= first["takeover_step"] + first["steps"] + 30
    assert first["steps"] + second["steps"] == attempt["operator_steps"]
    assert all(attempt["seconds"][phase] > 0 for phase in ("watching", "driving"))
    assert takeover_data.check(tmp_path / "b") == (2, [])


def test_hand_back_is_ignored_while_the_cube_is_not_held_up():
    count = iter(range(10_000))
    still = HandFrame(0.0, None, None, False, False, 0.0)

    def operator(seen):
        step = next(count)
        return Command(still, take_over=step >= 10, hand_back=step == 20, give_up=step >= 40)
    attempt = run_attempt(SortEnv(), SEED, Condition("handback", 0), operator, Stuck(1), TimeLog())
    assert (attempt.outcome, [p["end"] for p in attempt.parts], attempt.episodes) == ("gave up", ["gave up"], ())


def test_the_h_key_works_only_when_the_cube_is_up_and_t_works_again_after_it():
    state = {"engaged": True, "key_closed": True, "forward": 0.0, "take_over": True, "give_up": False, "can_hand_back": False}
    assert takeover.apply_key(ord("h"), state, "handback") and state["take_over"]
    state["can_hand_back"] = True
    assert takeover.apply_key(ord("h"), state, "takeovers") and state["take_over"]
    assert takeover.apply_key(ord("h"), state, "handback") and state["hand_back"] and not state["take_over"] and not state["engaged"]
    assert takeover.apply_key(ord("t"), state, "handback") and state["take_over"] and state["engaged"]
