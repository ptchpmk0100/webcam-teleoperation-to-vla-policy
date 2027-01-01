from __future__ import annotations

import ast
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

from rll import takeover, takeover_report

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kaggle_delay_study", ROOT / "tools" / "kaggle_delay_study.py")
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)


def _repo(root: Path) -> Path:
    for name in tool.CODE:
        path = root / name
        if path.suffix or name == "LICENSE":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        else:
            (path / "__pycache__").mkdir(parents=True)
            (path / "a.py").write_text(name)
            (path / "__pycache__" / "a.pyc").write_text("x")
    return root


def test_the_runner_and_the_study_agree_on_conditions_seeds_and_step_limit():
    assert set(tool.CONDITIONS) == {c.name for c in takeover.CONDITIONS}
    assert tool.TRAINING_SEEDS == takeover_report.TRAINING_SEEDS and tool.MAX_STEPS == takeover.MAX_STEPS


def test_pilot_bundle_holds_the_code_and_the_checkpoint_and_no_caches(tmp_path):
    checkpoint = tmp_path / "ck"
    checkpoint.mkdir()
    for name in ("config.json", "model.safetensors"):
        (checkpoint / name).write_text("{}")
    out = tmp_path / "b.zip"
    tool.bundle(out, checkpoint, None, _repo(tmp_path / "repo"))
    names = set(zipfile.ZipFile(out).namelist())
    assert {"start_checkpoint/model.safetensors", "src/a.py", "pyproject.toml", "delay_bundle.json"} <= names
    assert not [n for n in names if "__pycache__" in n]
    with pytest.raises(tool.Bad, match="already exists"):
        tool.bundle(out, checkpoint, None, tmp_path / "repo")


def test_an_incomplete_main_bundle_is_refused_before_anything_is_written(tmp_path):
    (tmp_path / "data" / "takeovers-0" / "dataset").mkdir(parents=True)
    with pytest.raises(tool.Bad, match="not a complete output"):
        tool.bundle(tmp_path / "b.zip", None, tmp_path / "data", _repo(tmp_path / "repo"))
    assert not (tmp_path / "b.zip").exists()


def test_finished_runs_of_earlier_sessions_are_skipped_and_seeds_go_round_the_conditions(tmp_path):
    assert len(tool.jobs([tmp_path])) == 10
    assert [s for _, s in tool.jobs([])[:3]] == [0] * 2 + [1]
    done = tmp_path / "delay-study" / "takeovers-0-seed0"
    done.mkdir(parents=True)
    assert len(tool.jobs([tmp_path])) == 10                         # a folder without result.json is not finished
    (done / "result.json").write_text("{}")
    left = tool.jobs([tmp_path])
    assert len(left) == 9 and ("takeovers-0", 0) not in left


@pytest.fixture
def fake_run(monkeypatch):
    """`run` with the preparation and the per-job process replaced; records which GPU got which job."""
    calls = []
    monkeypatch.setattr(tool, "prepare", lambda condition, work, sim: work / condition)

    def start(command, env, check):
        condition, seed = command[command.index("--condition") + 1], command[command.index("--seed") + 1]
        calls.append((env["CUDA_VISIBLE_DEVICES"], condition, seed))
        folder = Path(command[command.index("--out") + 1]) / f"{condition}-seed{seed}"
        folder.mkdir(parents=True)
        code = 1 if (condition, seed) == start.fail else 0
        if code == 0:
            (folder / "result.json").write_text("{}")
        return type("Done", (), {"returncode": code})

    start.fail = None
    monkeypatch.setattr(tool.subprocess, "run", start)
    return calls, start


def test_run_does_every_job_once(tmp_path, fake_run, capsys):
    calls, _ = fake_run
    assert tool.run(tmp_path / "out", tmp_path, "py", [], 2, 11, 1.5) == 0
    assert len({c[1:] for c in calls}) == len(calls) == 10
    assert "the study is complete" in capsys.readouterr().out


def test_run_starts_nothing_that_would_outlast_the_session_and_stops_after_a_failure(tmp_path, fake_run, capsys):
    calls, start = fake_run
    assert tool.run(tmp_path / "a", tmp_path, "py", [], 2, 1.0, 1.5) == 0
    assert calls == [] and "10 runs left" in capsys.readouterr().out
    start.fail = ("takeovers-0", "0")
    assert tool.run(tmp_path / "b", tmp_path, "py", [], 1, 11, 1.5) == 1
    assert len(calls) == 1 and "FAIL: takeovers-0-seed0" in capsys.readouterr().out


def test_images_that_cannot_be_made_fail_the_run_with_their_reason(tmp_path, fake_run, monkeypatch, capsys):
    def broken(condition, work, sim):
        raise tool.Bad("no renderer")

    monkeypatch.setattr(tool, "prepare", broken)
    assert tool.run(tmp_path / "out", tmp_path, "py", [], 2, 11, 1.5) == 1
    assert fake_run[0] == [] and "no renderer" in capsys.readouterr().out


def test_a_failing_command_ends_in_one_line_with_its_reason(tmp_path):
    with pytest.raises(tool.Bad, match="exit 3 .*the reason"):
        tool._call([sys.executable, "-c", "print('the reason'); raise SystemExit(3)"], tmp_path / "log")


def test_bad_arguments_fail_in_one_line(capsys):
    assert tool.main(["one", "--condition", "nope"]) == 1
    assert capsys.readouterr().out.startswith("FAIL: ")


def test_the_notebook_is_clean_and_compiles():
    notebook = json.loads((ROOT / "notebooks" / "delay_study_kaggle.ipynb").read_text())
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 5 and all(c["outputs"] == [] and c["execution_count"] is None for c in cells)
    for cell in cells:
        ast.parse("".join(cell["source"]))
    assert "lerobot[training,transformers-dep]==0.7.0" in "".join(cells[1]["source"])


def test_only_one_method_can_be_run_and_a_trained_policy_is_scored_not_trained(tmp_path, fake_run, capsys):
    calls, _ = fake_run
    job = tmp_path / "earlier" / "takeovers-0-seed0" / "sort-right_act_135-train" / "checkpoints" / "020000" / "pretrained_model"
    job.mkdir(parents=True)
    (job / "model.safetensors").write_text("x")
    assert tool.trained_before([tmp_path / "earlier"], "takeovers-0-seed0") == job
    assert tool.trained_before([tmp_path / "earlier"], "takeovers-0-seed1") is None
    assert tool.run(tmp_path / "out", tmp_path, "py", [tmp_path / "earlier"], 2, 11, 1.5, ["takeovers-0"]) == 0
    assert {condition for _, condition, _ in calls} == {"takeovers-0"} and len(calls) == 5
    assert "the study is complete" in capsys.readouterr().out
