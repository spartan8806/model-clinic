import json

import pytest
import torch

from model_clinic import _action


@pytest.fixture
def action_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Punctuation and spaces are part of the filename on every runner.
    model = tmp_path / "model (round 2).pt"
    torch.save({"final_norm.weight": torch.full((32,), 15.)}, model)
    monkeypatch.setenv("MODEL_PATH", str(model))
    monkeypatch.setenv("EXAM_ARGS", '--only "norm_drift"')
    monkeypatch.setenv("HEALTH_THRESHOLD", "0")
    monkeypatch.setenv("HEALTH_FORMAT", "text")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    return tmp_path


@pytest.mark.parametrize("mode", ["text", "json"])
def test_action_runs_one_exam_and_publishes_its_score(action_env, monkeypatch, capsys, mode):
    scores = []
    original = _action.run_exam
    def count_exam(args):
        health = original(args)
        scores.append(health.overall)
        return health

    monkeypatch.setattr(_action, "run_exam", count_exam)
    monkeypatch.setenv("HEALTH_FORMAT", mode)
    assert _action.main() == 0
    assert len(scores) == 1
    assert (action_env / "outputs").read_text().strip() == f"health_score={scores[0]}"
    stdout = capsys.readouterr().out
    if mode == "json":
        assert json.loads(stdout) == json.loads((action_env / "health-report.json").read_text())
        assert json.loads(stdout)["health_score"]["overall"] == scores[0]
    else:
        assert "VERDICT" in stdout


def test_action_fails_threshold_and_rejects_empty_checkpoint(action_env, monkeypatch):
    monkeypatch.setenv("HEALTH_THRESHOLD", "100")
    assert _action.main() == 1
    empty = action_env / "empty.pt"
    torch.save({"epoch": 1}, empty)
    monkeypatch.setenv("MODEL_PATH", str(empty))
    with pytest.raises(ValueError, match="no model weights"):
        _action.main()
