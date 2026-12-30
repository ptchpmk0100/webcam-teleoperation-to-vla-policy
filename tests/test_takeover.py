"""The delay study's recording side: the link, the handover, stored episodes, blocks, and the readings of the bars."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from teleop_il.assist import AssistedTeleop
from teleop_il.dataset import read_dataset
from teleop_il.teleop import HandFrame, Teleop

from rll import seeds, takeover, takeover_data, takeover_report
from rll.delay_link import DelayLine, one_way_steps
from rll.place import PlaceEnv
from rll.place_expert import PlaceExpert
from rll.takeover import (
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
    return PlaceEnv()


class Stuck:
    """A policy that follows the expert for `steps` steps, then stops moving: it always needs a takeover."""

    def __init__(self, steps: int) -> None:
        self._expert, self._limit = PlaceExpert(), steps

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
    # The same commands, `late` steps later, on a bare foundation loop: the arm must do exactly the same.
    env.reset(SEED)
    direct, path = AssistedTeleop(Teleop(), ee=env.ee_position, cube=env.cube_position), []
    for step in range(60):
        path.append(env.data.qpos.copy())
        env.step(direct.update(_hand(step - late)).joint_targets if step >= late else env.data.ctrl.copy())
    for step in range(late, 60):
        np.testing.assert_array_equal(seen[step].qpos, path[step - late])       # and the picture shows it `late` steps later


# ---- the handover --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("after", [5, 120])                                      # approaching; carrying the cube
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
    if after == 120:
        assert env.lift_height() > 0.03 and targets[-1][5] == pytest.approx(takeover.GRIPPER_CLOSED)


def test_taking_over_outside_the_hand_box_does_not_pull_the_arm_into_it(env):
    env.reset(SEED)
    joints = env.data.ctrl.copy()
    joints[1:3] += (-0.8, 1.0)                                                   # folded back: closer to the base than the box
    teleop = takeover.PlacingTeleop()
    teleop.resume_from(joints)
    start = teleop._target.copy()
    assert start[0] < Teleop()._cfg.low[0]
    for step in range(5):
        out = teleop.update(HandFrame(step * 0.05, np.full((21, 3), 0.5), None, True))
    np.testing.assert_allclose(out.info["target"], start, atol=1e-6)


# ---- attempts and what is stored -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("condition", takeover.CONDITIONS, ids=lambda c: c.name)
def test_a_stored_episode_is_the_operators_part_only_and_replays(env, condition):
    takeovers, late = condition.method == "takeovers", condition.delay_ms // 100
    attempt = run_attempt(env, SEED, condition, ScriptedOperator(40 if takeovers else None), Stuck(20), TimeLog())
    assert attempt.outcome == "placed"
    episode = attempt.episode
    assert attempt.takeover_step == (40 + late if takeovers else late)
    assert episode.steps == attempt.steps - attempt.takeover_step
    assert episode.time[0] == 0 and episode.initial_state["time"] == 0 and not episode.initial_state["succeeded"]
    np.testing.assert_array_equal(episode.qpos[0], episode.initial_state["qpos"])
    assert takeover_data.replays(PlaceEnv(), episode)
    assert not takeover_data.replays(PlaceEnv(), replace(episode, joint_targets=episode.joint_targets[:-30]))


def test_a_policy_that_places_the_cube_alone_stores_nothing_and_counts_as_watching(env):
    log = TimeLog()
    attempt = run_attempt(env, SEED, Condition("takeovers", 200), ScriptedOperator(10_000), PlaceExpert(), log)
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
    after = 20 if condition.method == "takeovers" else None
    result = run_block(env, condition, seeds_, lambda deadline: ScriptedOperator(after, deadline, clock), Stuck(10), folder,
                       seconds=seconds, clock=clock, wait=clock.wait, record=record)
    return result


def test_a_block_ends_at_its_time_drops_the_cut_attempt_and_its_time_log_adds_up(env, tmp_path):
    result = _block(env, tmp_path / "b", Condition("takeovers", 200), 46)
    assert result["complete"] and 46 <= result["seconds"] < 46 + takeover.RESET_SECONDS + 1
    assert sum(result["time_log_seconds"].values()) == pytest.approx(result["seconds"])
    assert all(result["time_log_seconds"][phase] > 0 for phase in takeover.PHASES)
    outcomes = [a["outcome"] for a in result["attempts"]]
    assert outcomes[-1] == "cut off" and set(outcomes[:-1]) == {"placed"}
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
    assert blocks == takeover.plan() and [b.number for b in blocks] == list(range(1, 19))
    for round_ in (1, 2, 3):
        mine = [b for b in blocks if b.round == round_]
        assert {b.condition for b in mine} == set(takeover.CONDITIONS) and len({b.seeds for b in mine}) == 1
    assert len({s for b in blocks for s in b.seeds}) == 600


def test_the_delay_blocks_of_seeds_share_nothing_with_any_other_block():
    from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS
    mine = ("DELAY_OPERATOR_SEEDS", "DELAY_PILOT_SEEDS", "DELAY_DEV_SEEDS")
    blocks = {k: set(v) for k, v in vars(seeds).items() if k.isupper()}
    blocks.update(FOUNDATION_TRAINING=set(range(2_000)), FOUNDATION_DEV=set(DEV_SEEDS), FOUNDATION_HELD_OUT=set(HELD_OUT_SEEDS))
    for name in mine:
        for other, values in blocks.items():
            assert other == name or blocks[name].isdisjoint(values), (name, other)


# ---- command line --------------------------------------------------------------------------------------------------------

def test_dry_run_command_writes_a_synthetic_block_that_the_study_does_not_count(tmp_path, capsys):
    argv = ["record", "--block", "2", "--dry-run", "--minutes", "0.03", "--runs-dir", str(tmp_path)]
    assert takeover.main(argv) == 0
    (folder,) = tmp_path.iterdir()
    data = json.loads((folder / "block.json").read_text())
    assert (data["condition"], data["source"], data["round"]) == ("demos-0", "synthetic", 1)
    assert takeover.recorded_blocks(tmp_path) == {}


@pytest.mark.parametrize("argv, message", [
    (["record", "--block", "19"], "--block is 1 to 18"),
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
    env.reset(SEED)
    old = takeover._picture(env, "nobody", {})
    for _ in range(20):
        env.step(env.data.ctrl + 0.3)
    view = takeover.PictureView(env.model)
    view.show(old)
    np.testing.assert_array_equal(view.data.qpos, old.qpos)
    np.testing.assert_array_equal(view.data.mocap_pos, old.mocap_pos)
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


# ---- one dataset per condition -------------------------------------------------------------------------------------------

def test_build_merges_the_three_blocks_of_each_condition_after_the_starting_demos(env, tmp_path):
    from teleop_il.dataset import DatasetWriter, record_episode
    writer = DatasetWriter(tmp_path / "start")
    writer.add(record_episode(env, PlaceExpert(), 5000, "expert"))
    writer.close({"task": "place"})
    runs = tmp_path / "runs"
    blocks = takeover.plan()
    for b in blocks[:-1]:
        _block(env, runs / f"s-delay-block-{b.number:02d}", b.condition, 14, {"block": b.number, "round": b.round}, b.seeds)
    with pytest.raises(ValueError, match="first block 18"):
        takeover_data.build(tmp_path / "start", runs)
    b = blocks[-1]
    _block(env, runs / f"s-delay-block-{b.number:02d}", b.condition, 14, {"block": b.number, "round": b.round}, b.seeds)
    out = takeover_data.build(tmp_path / "start", runs)
    record = json.loads((out / "datasets.json").read_text())
    for condition in takeover.CONDITIONS:
        data = read_dataset(out / condition.name / "dataset")
        assert data.episodes[0].source == "expert"
        assert len(data.episodes) == 1 + record["conditions"][condition.name]["operator_episodes"] >= 4
        rounds = [(e.seed - 8_200) // 200 for e in data.episodes[1:]]
        assert rounds == sorted(rounds) and set(rounds) == {0, 1, 2}


# ---- reading the bars ----------------------------------------------------------------------------------------------------

def _scores(p: dict[str, float], rng, spread=0.03):
    """Made-up results: 5 runs x 200 layouts per condition with the given success rates."""
    return {c.name: rng.random((5, 200)) < np.clip(p[c.name] + rng.normal(0, spread, (5, 1)), 0, 1) for c in takeover.CONDITIONS}


def _rates(change: float) -> dict[str, float]:
    return {"demos-0": 0.5, "takeovers-0": 0.6, "demos-200": 0.5, "takeovers-200": 0.6, "demos-400": 0.5, "takeovers-400": 0.6 + change}


def test_the_change_of_the_gap_is_recovered_from_made_up_scores():
    rng = np.random.default_rng(0)
    results = [takeover_report.change_of_gap(_scores(_rates(-0.3), rng), i) for i in range(30)]
    assert np.mean([r["change"] for r in results]) == pytest.approx(-30, abs=2)
    assert np.mean([r["met"] for r in results]) > 0.9


def test_no_change_of_the_gap_almost_never_meets_the_bar():
    rng = np.random.default_rng(1)
    results = [takeover_report.change_of_gap(_scores(_rates(0.0), rng), i) for i in range(200)]
    assert np.mean([r["met"] for r in results]) < 0.02
    inside = np.mean([r["over_training_runs"][0] <= 0 <= r["over_training_runs"][1] for r in results])
    assert inside > 0.9                                                          # nominal 0.95


def _write_scores(folder, scores):
    for name, runs in scores.items():
        for seed, run in enumerate(runs):
            failed = [int(s) for s, ok in zip(seeds.DELAY_DEV_SEEDS, run, strict=True) if not ok]
            path = folder / f"{name}-seed{seed}"
            path.mkdir(parents=True)
            (path / "result.json").write_text(json.dumps({
                "passed": True, "seed_block": "delay-dev", "max_steps": 600,
                "cells": [{"task": "place", "n": 200, "successes": 200 - len(failed), "failed_seeds": failed}]}))


def test_main_report_command_reads_the_kaggle_folder_and_refuses_a_missing_run(tmp_path, capsys):
    _write_scores(tmp_path, _scores(_rates(-0.4), np.random.default_rng(2)))
    assert takeover_report.main(["main", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "BAR MET" in text and "descriptive only" in text
    (tmp_path / "demos-0-seed3" / "result.json").unlink()
    assert takeover_report.main(["main", str(tmp_path)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def _pilot(outcomes: list[tuple[str, int]]) -> dict:
    return {"attempts": [{"outcome": o, "steps": s} for o, s in outcomes]}


def test_pilot_gates_follow_the_written_bars():
    good = {"demos-0": _pilot([("placed", 200)] * 6 + [("time limit", 600)] * 4),
            "demos-400": _pilot([("placed", 250)] * 6 + [("time limit", 600)] * 4),
            "takeovers-0": _pilot([("policy alone", 200)] * 6 + [("placed", 300)] * 4)}
    assert all(ok for ok, _ in takeover_report.pilot_gates(good, 52, 100))
    same_speed = {**good, "demos-400": _pilot([("placed", 249)] * 6 + [("time limit", 600)] * 4)}
    assert [ok for ok, _ in takeover_report.pilot_gates(same_speed, 52, 100)] == [True, False, True, True]
    one_lost = {**good, "takeovers-0": _pilot([("policy alone", 200)] * 6 + [("placed", 300)] * 3 + [("gave up", 90)])}
    assert [ok for ok, _ in takeover_report.pilot_gates(one_lost, 71, 100)] == [True, True, False, False]
    never = {**good, "demos-400": _pilot([("time limit", 600)] * 10)}
    assert takeover_report.pilot_gates(never, 30, 100)[1][0]                      # no success at all is "fewer", not an error
