"""HuggingFace TrainerCallback wrapper around ClinicMonitor."""

import math
import numbers

try:
    from transformers import TrainerCallback
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

    class TrainerCallback:
        """Stub when transformers is not installed."""
        pass


def _valid_log_every(log_every, fallback=100):
    """Positive int interval, or fallback when log_every is unusable."""
    if isinstance(log_every, bool):
        return fallback
    try:
        interval = int(log_every)
    except Exception:
        return fallback
    return interval if interval > 0 else fallback


def _is_log_boundary(step, log_every) -> bool:
    if isinstance(log_every, bool):
        return False
    try:
        interval = int(log_every)
    except Exception:
        return False
    if interval <= 0:
        return False
    try:
        return step % interval == 0
    except Exception:
        return False


def _coerce_step(state) -> int:
    try:
        return int(getattr(state, "global_step", 0) or 0)
    except Exception:
        return 0


def _coerce_loss(state):
    """Last logged loss if it is a finite real number, else None."""
    history = getattr(state, "log_history", None)
    if not history:
        return None
    try:
        last = history[-1]
    except Exception:
        return None
    if not isinstance(last, dict):
        return None
    loss = last.get("loss")
    if isinstance(loss, bool) or not isinstance(loss, numbers.Real):
        return None
    try:
        value = float(loss)
    except Exception:
        return None
    return value if math.isfinite(value) else None


class ClinicTrainerCallback(TrainerCallback):
    """Drop-in callback for HuggingFace ``Trainer``.

    Usage::

        from model_clinic import ClinicTrainerCallback

        trainer = Trainer(
            model=model,
            callbacks=[ClinicTrainerCallback(log_every=100)],
            ...
        )

    If wandb or mlflow are active (i.e. ``wandb.run`` or ``mlflow.active_run()``
    is not None), health metrics are automatically forwarded to them at the same
    ``log_every`` cadence.

    The model is resolved from the ``model=`` keyword transformers' callback
    handler passes (or a positional ``model`` argument). If no model is
    available yet (e.g. ``on_train_begin`` called without one), monitor
    creation is deferred until a later event supplies it instead of crashing.
    """

    def __init__(self, log_every=100, alert_on=None, log_fn=None):
        if not _HAS_TRANSFORMERS:
            raise ImportError(
                "ClinicTrainerCallback requires the `transformers` package. "
                "Install it with: pip install transformers"
            )
        self.log_every = log_every
        self.alert_on = alert_on
        self.log_fn = log_fn
        self.monitor = None
        self._model = None
        self._last_health = None
        self._last_findings = []

    def _resolve_model(self, model=None, kwargs=None):
        if model is not None:
            return model
        if kwargs:
            return kwargs.get("model")
        return None

    def _ensure_monitor(self, model=None):
        """Create the monitor if a model is available; never raise."""
        if getattr(self, "monitor", None) is not None:
            return self.monitor
        candidate = model if model is not None else getattr(self, "_model", None)
        if candidate is None:
            return None
        self._model = candidate
        try:
            from model_clinic._monitor import ClinicMonitor
            self.monitor = ClinicMonitor(
                candidate,
                log_every=_valid_log_every(getattr(self, "log_every", 100)),
                alert_on=self.alert_on,
                log_fn=self.log_fn,
            )
        except Exception:
            # Unusable model (no named_parameters, etc.): stay model-less
            # and retry if a later event supplies a real model.
            self.monitor = None
        return self.monitor

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        resolved = self._resolve_model(model, kwargs)
        if resolved is not None:
            self._model = resolved
        self._ensure_monitor(resolved)

    def _snapshot_health(self):
        """Static-diagnose the current weights and remember health + findings."""
        model = getattr(self, "_model", None)
        if model is None:
            return
        try:
            from model_clinic._health_score import compute_health_score
            from model_clinic.clinic import diagnose
            state_dict = model.state_dict()
            self._last_findings = diagnose(state_dict)
            self._last_health = compute_health_score(self._last_findings)
        except Exception:
            pass  # health snapshot is best-effort; monitoring continues regardless

    def on_step_end(self, args, state, control, model=None, **kwargs):
        resolved = self._resolve_model(model, kwargs)
        if resolved is not None and getattr(self, "_model", None) is None:
            self._model = resolved
        self._ensure_monitor(resolved)

        step = _coerce_step(state)
        monitor = getattr(self, "monitor", None)
        if monitor is not None:
            try:
                monitor.step(step, loss=_coerce_loss(state))
            except Exception:
                pass  # monitoring must never crash training

        # At each log_every boundary, snapshot real health from the current
        # weights, then forward it to active trackers.
        if _is_log_boundary(step, getattr(self, "log_every", 100)):
            if getattr(self, "_model", None) is not None:
                self._snapshot_health()
            if getattr(self, "_last_health", None) is not None:
                self._forward_to_trackers(step)

    def _forward_to_trackers(self, step: int):
        """Forward the most recent health snapshot to wandb / mlflow if active."""
        health = getattr(self, "_last_health", None)
        findings = getattr(self, "_last_findings", []) or []
        if health is None:
            return

        # wandb
        try:
            import wandb as _wandb
            if getattr(_wandb, "run", None) is not None:
                from model_clinic._integrations import _build_metrics, _build_finding_counts
                metrics = _build_metrics(health, findings, "model_health")
                metrics.update(_build_finding_counts(findings, "model_health"))
                if metrics:
                    _wandb.log(metrics, step=step)
        except Exception:
            pass

        # mlflow
        try:
            import mlflow as _mlflow
            if _mlflow.active_run() is not None:
                from model_clinic._integrations import _build_metrics
                raw = _build_metrics(health, findings, "model_health")
                mlflow_metrics = {k.replace("/", "."): v for k, v in raw.items()}
                if mlflow_metrics:
                    _mlflow.log_metrics(mlflow_metrics, step=step)
        except Exception:
            pass

    def on_train_end(self, args, state, control, model=None, **kwargs):
        monitor = getattr(self, "monitor", None)
        if monitor is None:
            return
        try:
            monitor.close()
        except Exception:
            pass
        try:
            summary = monitor.summary()
        except Exception:
            return
        try:
            print(f"\n-- ClinicMonitor Summary --")
            print(f"  Steps: {summary.total_steps}")
            print(f"  Alerts: {summary.total_alerts}")
            if summary.alerts_by_condition:
                for cond, count in sorted(summary.alerts_by_condition.items()):
                    print(f"    {cond}: {count}")
            print()
        except Exception:
            pass
