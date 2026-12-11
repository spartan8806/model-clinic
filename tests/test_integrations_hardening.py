"""Hardening tests: optional-dependency guards, NaN handling, HF callback
signature compatibility and missing-model handling."""

import math
import sys
import warnings
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from model_clinic._types import Finding, HealthScore
from model_clinic._integrations import (
    MLflowCallback,
    TensorBoardCallback,
    WandbCallback,
    _build_finding_counts,
    _build_metrics,
    log_health_to_mlflow,
    log_health_to_wandb,
)


def _health(overall=82, grade="B", categories=None):
    if categories is None:
        categories = {"weights": 90, "stability": 75, "activations": 95, "output": 85}
    return HealthScore(overall=overall, grade=grade, categories=categories, summary="t")


def _findings():
    return [
        Finding(condition="dead_neurons", severity="ERROR", param_name="w"),
        Finding(condition="norm_drift", severity="WARN", param_name="x"),
    ]


def _assert_all_finite(metrics):
    for key, value in metrics.items():
        assert isinstance(value, (int, float)) and not isinstance(value, bool) or isinstance(value, bool), key
        assert math.isfinite(float(value)), f"{key}={value!r} is not finite"


class _BoomFinder:
    """Import finder that raises a non-ImportError for blocked modules."""

    def __init__(self, blocked):
        self.blocked = blocked

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.blocked or fullname.split(".")[0] in self.blocked:
            raise RuntimeError(f"broken install: {fullname}")
        return None


@contextmanager
def _broken_import(*names):
    saved = {n: sys.modules.pop(n, None) for n in names}
    finder = _BoomFinder(set(names))
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name, mod in saved.items():
            if mod is not None:
                sys.modules[name] = mod


# ── NaN / non-finite handling in _build_metrics ───────────────────────────────

class TestNonFiniteMetrics:
    def test_nan_and_inf_values_dropped(self):
        health = _health(
            overall=float("nan"),
            grade="?",
            categories={
                "weights": float("inf"),
                "stability": float("nan"),
                "activations": float("-inf"),
                "output": 85,
            },
        )
        metrics = _build_metrics(health, [], "mh")
        assert "mh/overall_score" not in metrics
        assert "mh/weights_score" not in metrics
        assert "mh/stability_score" not in metrics
        assert "mh/activations_score" not in metrics
        assert metrics["mh/output_score"] == 85
        _assert_all_finite(metrics)

    def test_finite_values_preserved(self):
        metrics = _build_metrics(_health(overall=77), _findings(), "mh")
        assert metrics["mh/overall_score"] == 77
        assert metrics["mh/n_errors"] == 1
        assert metrics["mh/n_warnings"] == 1
        _assert_all_finite(metrics)

    def test_none_and_string_category_values_dropped(self):
        health = _health(categories={"weights": "bad", "stability": None, "output": 10})
        metrics = _build_metrics(health, [], "mh")
        assert "mh/weights_score" not in metrics
        assert "mh/stability_score" not in metrics
        assert metrics["mh/output_score"] == 10

    def test_none_categories_and_none_health_do_not_crash(self):
        health = HealthScore(overall=50, grade="D", categories=None)
        metrics = _build_metrics(health, [], "mh")
        # Missing categories fall back to the 100 default.
        assert metrics["mh/weights_score"] == 100

        metrics = _build_metrics(None, None, "mh")  # type: ignore[arg-type]
        assert "mh/overall_score" not in metrics
        assert metrics["mh/n_errors"] == 0
        _assert_all_finite(metrics)

    def test_none_findings_do_not_crash(self):
        assert _build_metrics(_health(), None, "mh")["mh/n_errors"] == 0
        assert _build_finding_counts(None, "mh") == {}

    def test_unhashable_grade_does_not_crash(self):
        health = _health(grade=["A"])  # type: ignore[arg-type]
        metrics = _build_metrics(health, [], "mh")
        assert metrics["mh/grade_numeric"] == 0


# ── Loggers never receive NaN ─────────────────────────────────────────────────

class TestLoggersNeverReceiveNaN:
    def _nan_health(self):
        return _health(
            overall=float("nan"),
            categories={"weights": float("inf"), "stability": float("nan")},
        )

    def test_wandb_callback_filters_nan(self):
        mock = MagicMock()
        mock.run = MagicMock()
        cb = WandbCallback(log_every=1)
        cb._wandb = mock
        cb.run = mock.run
        cb.on_step(0, self._nan_health(), _findings())
        assert mock.log.called
        _assert_all_finite(mock.log.call_args[0][0])

    def test_mlflow_callback_filters_nan(self):
        mock = MagicMock()
        mock.active_run.return_value = MagicMock()
        cb = MLflowCallback(log_every=1)
        cb._mlflow = mock
        cb.on_step(0, self._nan_health(), _findings())
        assert mock.log_metrics.called
        _assert_all_finite(mock.log_metrics.call_args[0][0])

    def test_tensorboard_callback_filters_nan(self):
        writer = MagicMock()
        cb = TensorBoardCallback(writer=writer, log_every=1)
        cb.on_step(0, self._nan_health(), _findings())
        assert writer.add_scalar.called
        for call in writer.add_scalar.call_args_list:
            (tag, value), kwargs = call[0], call[1]
            assert math.isfinite(float(value)), f"{tag}={value!r}"

    def test_log_health_helpers_filter_nan(self, monkeypatch):
        nan_health = self._nan_health()

        fake_wandb = MagicMock()
        fake_wandb.run = MagicMock()
        monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
        log_health_to_wandb(nan_health, None, step=0)
        assert fake_wandb.log.called
        _assert_all_finite(fake_wandb.log.call_args[0][0])

        fake_mlflow = MagicMock()
        fake_mlflow.active_run.return_value = MagicMock()
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
        log_health_to_mlflow(nan_health, None, step=0)
        assert fake_mlflow.log_metrics.called
        _assert_all_finite(fake_mlflow.log_metrics.call_args[0][0])


# ── Optional-dependency guards ────────────────────────────────────────────────

class TestOptionalDependencyGuards:
    def test_callbacks_construct_and_step_without_wandb_mlflow(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "wandb", None)
        monkeypatch.setitem(sys.modules, "mlflow", None)
        health = _health()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            WandbCallback(log_every=1).on_step(0, health, [])
            MLflowCallback(log_every=1).on_step(0, health, [])
            TensorBoardCallback(writer=None, log_every=1).on_step(0, health, [])
            log_health_to_wandb(health, [], step=0)
            log_health_to_mlflow(health, [], step=0)

    def test_broken_wandb_install_does_not_crash(self):
        with _broken_import("wandb"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cb = WandbCallback(log_every=1)
                cb.on_step(0, _health(), [])
                log_health_to_wandb(_health(), [], step=0)

    def test_broken_mlflow_install_does_not_crash(self):
        with _broken_import("mlflow"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cb = MLflowCallback(log_every=1)
                cb.on_step(0, _health(), [])
                log_health_to_mlflow(_health(), [], step=0)

    def test_broken_tensorboard_install_does_not_crash(self):
        with _broken_import("tensorboard", "torch"):
            writer = MagicMock()
            # Explicit writer must work even if tensorboard/torch imports blow up.
            cb = TensorBoardCallback(writer=writer, log_every=1)
            cb.on_step(0, _health(), [])
            assert writer.add_scalar.called
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                TensorBoardCallback(writer=None, log_every=1).on_step(0, _health(), [])

    def test_diagnose_unaffected_by_missing_trackers(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "wandb", None)
        monkeypatch.setitem(sys.modules, "mlflow", None)
        monkeypatch.setitem(sys.modules, "tensorboard", None)
        from model_clinic import diagnose

        findings = diagnose({"w": torch.eye(4)})
        assert isinstance(findings, list)

    def test_package_imports_without_optional_deps(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "wandb", None)
        monkeypatch.setitem(sys.modules, "mlflow", None)
        import model_clinic

        assert model_clinic.WandbCallback is WandbCallback

    def test_explicit_duck_typed_run_logs_without_wandb_package(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "wandb", None)

        class FakeRun:
            def __init__(self):
                self.logged = None

            def log(self, metrics, step=None):
                self.logged = (metrics, step)

        run = FakeRun()
        cb = WandbCallback(run=run, log_every=1)
        cb._wandb = None
        cb.on_step(3, _health(overall=float("nan")), _findings())
        assert run.logged is not None
        metrics, step = run.logged
        assert step == 3
        _assert_all_finite(metrics)

    def test_tensorboard_bare_instance_del_and_close_do_not_crash(self):
        bare = object.__new__(TensorBoardCallback)
        bare.close()  # no _writer/_owns_writer attributes at all
        bare.__del__()

    def test_invalid_log_every_does_not_crash_on_step(self):
        writer = MagicMock()
        for bad in (0, -1, None, "ten"):
            WandbCallback(log_every=bad).on_step(0, _health(), [])
            MLflowCallback(log_every=bad).on_step(0, _health(), [])
            TensorBoardCallback(writer=writer, log_every=bad).on_step(0, _health(), [])
        assert not writer.add_scalar.called

    def test_none_health_and_findings_do_not_crash_callbacks(self):
        mock = MagicMock()
        mock.run = MagicMock()
        cb = WandbCallback(log_every=1)
        cb._wandb = mock
        cb.run = mock.run
        cb.on_step(0, None, None)  # type: ignore[arg-type]

        writer = MagicMock()
        TensorBoardCallback(writer=writer, log_every=1).on_step(0, None, None)  # type: ignore[arg-type]
        assert writer.add_scalar.called


# ── ClinicTrainerCallback ─────────────────────────────────────────────────────

def _clinic_cb(*args, **kwargs):
    pytest.importorskip("transformers")
    from model_clinic._hf_callback import ClinicTrainerCallback

    return ClinicTrainerCallback(*args, **kwargs)


def _tiny_model():
    return torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))


def _state(step=1, loss=1.0, **extra):
    ns = {"global_step": step, "log_history": [{"loss": loss}]}
    ns.update(extra)
    return SimpleNamespace(**ns)


class TestClinicTrainerCallbackHardening:
    def test_init_sets_model_none_and_snapshot_before_begin_is_safe(self):
        cb = _clinic_cb(log_every=1)
        assert cb._model is None
        assert cb.monitor is None
        cb._snapshot_health()  # must not raise AttributeError

    def test_on_train_begin_without_model_does_not_crash(self):
        cb = _clinic_cb(log_every=1)
        cb.on_train_begin(None, _state(), None)  # no model kwarg at all
        assert cb.monitor is None
        cb.on_train_begin(None, _state(), None, model=None)
        assert cb.monitor is None

    def test_on_train_begin_with_unusable_model_does_not_crash(self):
        cb = _clinic_cb(log_every=1)
        cb.on_train_begin(None, _state(), None, model=object())
        assert cb.monitor is None

    def test_missing_model_at_begin_then_lazy_creation_on_step_end(self):
        cb = _clinic_cb(log_every=1)
        model = _tiny_model()
        cb.on_train_begin(None, _state(0), None)  # no model yet
        assert cb.monitor is None
        cb.on_step_end(None, _state(1), None, model=model)
        assert cb.monitor is not None
        assert cb._last_health is not None
        cb.on_train_end(None, _state(1), None)
        assert cb.monitor._hooks == []

    def test_on_step_end_before_train_begin_does_not_crash(self):
        cb = _clinic_cb(log_every=1)
        cb.on_step_end(None, _state(1), None)
        cb.on_step_end(None, _state(1), None, model=None)

    def test_on_step_end_tolerates_state_variants(self):
        cb = _clinic_cb(log_every=1)
        cb.monitor = MagicMock()
        cb._model = _tiny_model()
        # No log_history attribute, None history, empty history, NaN loss,
        # missing global_step, non-dict history entries.
        for state in (
            SimpleNamespace(global_step=0),
            SimpleNamespace(global_step=0, log_history=None),
            SimpleNamespace(global_step=0, log_history=[]),
            SimpleNamespace(global_step=0, log_history=[{"loss": float("nan")}]),
            SimpleNamespace(global_step=0, log_history=[{"other": 1}]),
            SimpleNamespace(global_step=0, log_history=["bogus"]),
            SimpleNamespace(log_history=[{"loss": 2.0}]),
            SimpleNamespace(global_step=None, log_history=None),
        ):
            cb.on_step_end(None, state, None)
        # NaN / missing losses must be passed to the monitor as None.
        losses = [c.kwargs["loss"] for c in cb.monitor.step.call_args_list if "loss" in c.kwargs]
        assert all(loss is None or math.isfinite(loss) for loss in losses)

    def test_on_train_end_without_begin_and_twice(self):
        cb = _clinic_cb(log_every=1)
        cb.on_train_end(None, _state(), None)
        cb.on_train_end(None, _state(), None, model=_tiny_model())

    def test_extra_transformers_kwargs_are_absorbed(self):
        cb = _clinic_cb(log_every=1)
        model = _tiny_model()
        extra = dict(
            model=model,
            processing_class=None,
            optimizer=None,
            lr_scheduler=None,
            train_dataloader=None,
            eval_dataloader=None,
        )
        cb.on_train_begin(None, _state(0), None, **extra)
        assert cb.monitor is not None
        cb.on_step_end(None, _state(1), None, **extra)
        assert cb._last_health is not None
        cb.on_train_end(None, _state(1), None, **extra)
        assert cb.monitor._hooks == []

    def test_real_transformers_callback_handler_dispatch(self):
        """Exercise the actual CallbackHandler.call_event path (transformers>=4/5)."""
        from transformers.trainer_callback import CallbackHandler

        model = _tiny_model()
        cb = _clinic_cb(log_every=1)
        handler = CallbackHandler(
            [cb], model=model, processing_class=None, optimizer=None, lr_scheduler=None
        )
        state = _state(1)
        control = SimpleNamespace()
        handler.on_train_begin(None, state, control)
        handler.on_step_end(None, state, control)
        assert cb._last_health is not None
        handler.on_train_end(None, state, control)
        assert cb.monitor._hooks == []

    def test_signature_accepts_base_class_call_shape(self):
        import inspect

        from model_clinic._hf_callback import ClinicTrainerCallback
        from transformers import TrainerCallback

        for name in ("on_train_begin", "on_step_end", "on_train_end"):
            params = inspect.signature(getattr(ClinicTrainerCallback, name)).parameters
            assert {"args", "state", "control"} <= set(params), name
            assert any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()), name
            base_params = inspect.signature(getattr(TrainerCallback, name)).parameters
            assert {"args", "state", "control"} <= set(base_params)

    def test_forward_to_trackers_filters_nan(self, monkeypatch):
        cb = _clinic_cb(log_every=1)
        cb._last_health = _health(
            overall=float("nan"),
            categories={"weights": float("inf"), "stability": float("nan")},
        )
        cb._last_findings = _findings()

        fake_wandb = MagicMock()
        fake_wandb.run = MagicMock()
        monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
        fake_mlflow = MagicMock()
        fake_mlflow.active_run.return_value = MagicMock()
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

        cb._forward_to_trackers(5)
        assert fake_wandb.log.called
        _assert_all_finite(fake_wandb.log.call_args[0][0])
        assert fake_mlflow.log_metrics.called
        _assert_all_finite(fake_mlflow.log_metrics.call_args[0][0])

    def test_forward_to_trackers_absent_trackers_do_not_crash(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "wandb", None)
        monkeypatch.setitem(sys.modules, "mlflow", None)
        cb = _clinic_cb(log_every=1)
        cb._last_health = _health()
        cb._last_findings = _findings()
        cb._forward_to_trackers(0)

    def test_invalid_log_every_does_not_crash(self):
        cb = _clinic_cb(log_every=0)
        model = _tiny_model()
        cb.on_train_begin(None, _state(0), None, model=model)
        cb.on_step_end(None, _state(1), None, model=model)
        cb.on_train_end(None, _state(1), None)
