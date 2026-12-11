"""activation-repair CLI gates: no vacuous saves, rollback when net-worse."""

import sys

import pytest
import torch
from torch import nn

from model_clinic._repair import activation as activation_mod
from model_clinic._tools import activation_cmd


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(4, 4)
        self.l2 = nn.Linear(4, 4)

    def forward(self, x):
        return self.l2(self.l1(x))


def _run_repair(monkeypatch, tmp_path, destructive_seq, layers=("l1",), extra=()):
    model = TinyNet()
    original = model.l1.weight.clone()
    monkeypatch.setattr(activation_cmd, "_load_model", lambda args: model)
    monkeypatch.setattr(activation_cmd, "_get_calibration", lambda args, m=None: [torch.zeros(1, 4)])
    monkeypatch.setattr(activation_mod, "activation_audit", lambda *a, **kw: {})
    seq = iter(destructive_seq)
    monkeypatch.setattr(activation_mod, "find_destructive_layers", lambda stats: next(seq))
    out = tmp_path / "repaired.pt"
    argv = ["model-clinic-activation-repair", "ignored.pt", "--model-class", "x.Y",
            "--strategy", "shrink", "-o", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    activation_cmd.main_repair()
    return model, original, out


def test_repair_rolls_back_and_does_not_save_when_net_worse(monkeypatch, tmp_path):
    model, original, out = _run_repair(monkeypatch, tmp_path, [["l1"], ["l1", "l2"]])
    assert not out.exists()
    assert torch.equal(model.l1.weight, original)


def test_repair_saves_when_audit_improves(monkeypatch, tmp_path):
    model, original, out = _run_repair(monkeypatch, tmp_path, [["l1"], []])
    assert out.exists()
    assert not torch.equal(model.l1.weight, original)


def test_repair_no_save_when_nothing_matched(monkeypatch, tmp_path):
    # "ghost" is not a module in TinyNet, so activation_repair repairs nothing.
    model, original, out = _run_repair(
        monkeypatch, tmp_path, [["ghost"]], layers=("ghost",))
    assert not out.exists()
    assert torch.equal(model.l1.weight, original)


def test_repair_no_rollback_flag_saves_even_when_net_worse(monkeypatch, tmp_path):
    model, original, out = _run_repair(
        monkeypatch, tmp_path, [["l1"], ["l1", "l2"]], extra=("--no-rollback",))
    assert out.exists()
    assert not torch.equal(model.l1.weight, original)


def test_main_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(activation_cmd, "main_repair", lambda: calls.append("repair"))
    monkeypatch.setattr(activation_cmd, "main_audit", lambda: calls.append("audit"))

    # cli.py style: subcommand folded into argv[0]
    monkeypatch.setattr(sys, "argv", ["model-clinic activation-repair", "ckpt.pt"])
    activation_cmd.main()
    assert calls[-1] == "repair" and sys.argv[1] == "ckpt.pt"

    monkeypatch.setattr(sys, "argv", ["model-clinic activation-audit", "ckpt.pt"])
    activation_cmd.main()
    assert calls[-1] == "audit" and sys.argv[1] == "ckpt.pt"

    # Direct style: subcommand still in argv[1] gets stripped
    monkeypatch.setattr(sys, "argv", ["prog", "activation-repair", "ckpt.pt"])
    activation_cmd.main()
    assert calls[-1] == "repair" and sys.argv == ["prog", "ckpt.pt"]

    monkeypatch.setattr(sys, "argv", ["prog", "activation-audit", "ckpt.pt"])
    activation_cmd.main()
    assert calls[-1] == "audit" and sys.argv == ["prog", "ckpt.pt"]
