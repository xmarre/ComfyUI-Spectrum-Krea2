# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 xmarre
import contextvars
import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from .forecast import History, ForecastUnavailable

LOG = logging.getLogger(__name__)
CURRENT = contextvars.ContextVar("spectrum_krea2_session", default=None)
REPORTS = contextvars.ContextVar("spectrum_krea2_reports", default=None)
# Invocation-scoped native-only controls. The original flag remains SA-only
# so SA quality comparisons cannot suppress unrelated nested Euler/ER-SDE runs.
# Scale-Locked planner isolation uses the separate all-solver flag.
FORCE_NATIVE = contextvars.ContextVar("spectrum_krea2_force_native", default=False)
FORCE_NATIVE_ALL_SAMPLERS = contextvars.ContextVar(
    "spectrum_krea2_force_native_all_samplers", default=False
)
# Diff-Aid regime of a stream before its first evaluation.
UNOBSERVED = object()
# Bound on the per-invocation Diff-Aid gain trace in the report.
DIFFAID_GAIN_REPORT_LIMIT = 64


@dataclass
class Stream:
    history: History
    route: str | None = None
    last_step: int = -1
    last_actual: int = -1
    actual_anchors: int = 0
    # Diff-Aid sigma-window gain shared by every retained history anchor.
    diffaid_regime: object = UNOBSERVED
    # NAG sigma-window regime (guided or not) shared by every retained anchor.
    nag_regime: object = UNOBSERVED
    feature_attempted_anchors: set = field(default_factory=set)


@dataclass
class Session:
    binding: object
    config: object
    coordinates: list
    model: object
    weight_identity: object
    batch: int
    spatial: tuple
    stage: str = "standalone"
    step: int = 0
    active_step: int | None = None
    predict_calls: int = 0
    streams: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    reasons: Counter = field(default_factory=Counter)
    disabled_reason: str | None = None
    peak_history_bytes: int = 0
    weight_owner: object = None
    patch_policy: object = None
    native_only: bool = False
    pece_enabled: bool = False
    pece_corrector_order: int = 0
    pece_pending_step: int | None = None
    pece_sigmas: tuple = ()
    # Set when Spectrum served a forecast for the current denoiser opportunity.
    served_forecast: bool = False
    # Set by the SA PECE adapter for a predicted phase the solver will not consume.
    solver_skip: bool = False
    sa_dense_steps: list = field(default_factory=list)
    # First outer step of the current numerical regime: a Diff-Aid gain or a
    # planned Sol attention route. Solver dense outputs must not extrapolate
    # across a change of the evaluated operator.
    anchor_regime_start: int = 0
    # Diff-Aid gain of the latest actual evaluation of any stream. The gain
    # depends only on the evaluation sigma, so it is shared by all branches.
    diffaid_regime: object = UNOBSERVED
    # An SA-PECE regime boundary forces ALL separately evaluated CFG branches
    # of this predicted phase to be actual. A session-wide record changes after
    # the first branch, so comparing it alone would skip later branches.
    force_native_step: int | None = None
    # The early ModeExplorer operator must never share forecast history with the native regime.
    mode_explorer_regime: bool | None = None
    # Attention route (native, dense or sol) of the latest actual evaluation,
    # PECE corrections included.
    attention_route: str | None = None
    # Outer step a native PECE correction is evaluating, else None.
    correction_step: int | None = None
    # Routes realized by the branches of each (step, phase) evaluation. The
    # solver combines branches into one anchor; a mixed set taints it.
    step_routes: dict = field(default_factory=dict)
    # model_function_wrapper qualified at sampler entry.
    model_function_wrapper: object = None
    # Denoiser sigma of every outer step, for diagnostics only.
    sigmas: tuple = ()
    # Diff-Aid sigma-window gain at its first evaluation and at every change.
    diffaid_gains: list = field(default_factory=list)
    denoiser_decisions: list = field(default_factory=list)
    # NAG regime of the latest actual evaluation of any stream.
    nag_regime: object = UNOBSERVED
    # NAG installation found in the sampler's model options (qualified or not).
    nag_present: bool = False

    def disable(self, reason):
        if self.disabled_reason is None:
            self.disabled_reason = reason
            LOG.warning("Spectrum Krea 2: native fallback: %s", reason)
        self.streams.clear()

    def reason(self, reason):
        self.reasons[reason] += 1
        if self.config.debug and self.reasons[reason] == 1:
            LOG.info("Spectrum Krea 2: actual evaluation: %s", reason)

    def note_diffaid_gain(self, step, gains):
        if len(self.diffaid_gains) < DIFFAID_GAIN_REPORT_LIMIT:
            self.diffaid_gains.append({
                "step": step,
                "sigma": self.sigmas[step] if step < len(self.sigmas) else None,
                "gain": list(gains)})

    def note_decision(self, route, options, reason=None, stream=None):
        mode = getattr(self.patch_policy, "mode_explorer", None)
        if len(self.denoiser_decisions) >= 256 or not (
            self.config.debug or (mode is not None and getattr(mode.settings, "diagnostics", False))
        ):
            return
        step = self.correction_step if self.correction_step is not None else self.active_step
        entry = {"step": step, "route": route, "branches": list(options.get("cond_or_uncond", ())),
                 "sigma": self.sigmas[step] if step is not None and step < len(self.sigmas) else None}
        if reason is not None:
            entry["reason"] = reason
        if route == "actual" and mode is not None and mode.feature_attempted is not None:
            entry["feature_edit_attempted"] = mode.feature_attempted(options)
        if stream is not None:
            retained = stream.history.coordinates
            anchors = retained[-1:] if route == "bootstrap" else retained
            entry["feature_anchor_steps"] = [
                self.coordinates.index(coordinate) for coordinate in anchors
                if coordinate in stream.feature_attempted_anchors
            ]
        self.denoiser_decisions.append(entry)

    def nag_report(self):
        if not self.nag_present:
            return None
        nag = getattr(self.patch_policy, "nag", None)
        if nag is None:
            status = "rejected"
        elif self.native_only:
            status = "native_only"
        elif self.disabled_reason is not None:
            status = "disabled"
        else:
            status = "active"
        return {"qualified": nag is not None, "status": status,
                "configuration": nag.describe() if nag is not None else None,
                "nag_actual": self.counts["nag_actual"],
                "nag_actual_expected": self.counts["nag_actual_expected"],
                "nag_forecast": self.counts["nag_forecast"],
                "nag_pece_solver_skip": self.counts["nag_pece_solver_skip"],
                "regime_resets": self.counts["nag_regime_reset"]}

    @property
    def nbytes(self):
        return sum(s.history.nbytes for s in self.streams.values())

    def stream(self, key):
        if key not in self.streams:
            if len(self.streams) >= 16:
                self.disable("conditioning stream limit reached")
                return None
            self.streams[key] = Stream(History(self.config))
        return self.streams[key]

    def forecast_mode(self, stream):
        """None for an actual call, else "bootstrap" or "regression"."""
        step = self.active_step
        if self.native_only:
            return None
        if step is None or stream.last_step >= step:
            return None
        if step >= len(self.coordinates) - self.config.tail:
            return None
        if (self.config.bootstrap_active and step == 1 and step >= self.config.warmup
                and stream.last_actual == 0 and len(stream.history.features) == 1):
            return "bootstrap"
        if step < max(self.config.warmup, self.config.degree + 1):
            return None
        if len(stream.history.features) < self.config.degree + 1:
            return None
        window = min(4, self.config.window + math.floor(self.config.growth * stream.actual_anchors))
        return "regression" if step - stream.last_actual <= window else None

    def should_forecast(self, stream):
        return self.forecast_mode(stream) is not None

    def observe(self, stream, feature):
        budget = self.config.budget_mb * 1024 * 1024
        required = feature.numel() * feature.element_size()
        if required * (self.config.degree + 1) > budget:
            stream.history.clear()
            self.reason("history budget too small for the required actual anchors")
            return
        # Evict before retaining the new feature. All streams share one budget.
        while self.nbytes + required > budget:
            largest = max(self.streams.values(), key=lambda s: s.history.nbytes)
            if not largest.history.features:
                break
            largest.history.trim()
        stream.history.observe(self.coordinates[self.active_step], feature)
        stream.last_actual = self.active_step
        stream.actual_anchors += 1
        self.peak_history_bytes = max(self.peak_history_bytes, self.nbytes)

    def report(self):
        mode = getattr(self.patch_policy, "mode_explorer", None)
        spectrum_policy = (
            "full" if getattr(mode.settings, "full_spectrum", False) else "guarded"
        ) if mode is not None else "spectrum_only"
        return {"mode_explorer_spectrum_policy": spectrum_policy, "actual": self.counts["actual"], "forecast": self.counts["forecast"],
                "denoiser_calls": self.counts["actual"] + self.counts["forecast"],
                "outer_steps": self.step, "peak_history_bytes": self.peak_history_bytes,
                "bootstrap_forecast": self.counts["bootstrap"],
                "pece_corrector_calls": self.counts["pece_correction"],
                "pece_corrector_evaluations": self.counts["pece_correction_native"],
                "sa_ephemeral_forecasts": self.counts["sa_ephemeral_forecast"],
                "sa_dense_outputs": self.counts["sa_dense_output"],
                "sa_dense_modes": {"hold": self.counts["sa_dense_hold"],
                                   "guard_hold": self.counts["sa_dense_guard_hold"],
                                   "extrapolation": self.counts["sa_dense_extrapolation"],
                                   "soft_extrapolation": self.counts["sa_dense_soft_extrapolation"]},
                "sa_dense_steps": list(self.sa_dense_steps),
                "sa_pece_forecast_policy": self.config.sa_pece_forecast_policy,
                "sa_pece_skipped_predictions": self.counts["pece_solver_skip"],
                "effective_config": {"preset": self.config.preset, "warmup": self.config.warmup,
                                     "tail": self.config.tail, "window": self.config.window,
                                     "degree": self.config.degree,
                                     "bootstrap": self.config.bootstrap_active,
                                     "extrapolation_guard_enabled": self.config.extrapolation_guard_enabled,
                                     "extrapolation_guard_scope": self.config.extrapolation_guard_scope,
                                     "max_extrapolation_span_ratio": self.config.max_extrapolation_span_ratio},
                "fallback": self.disabled_reason, "actual_reasons": dict(self.reasons),
                "diffaid_gains": [dict(entry) for entry in self.diffaid_gains],
                "native_only": self.native_only, "stage": self.stage,
                "nag": self.nag_report(),
                "denoiser_decisions": list(self.denoiser_decisions),
                "mode_explorer_native_steps": self.counts["mode_explorer_native_steps"]}
