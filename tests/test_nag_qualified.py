"""Scale-Locked Krea 2 NAG qualification and guidance-regime boundaries."""
from dataclasses import dataclass, replace
from functools import partial
from types import ModuleType, SimpleNamespace
import sys
import types
import uuid

import pytest
import torch

from comfyui_spectrum_krea2.qualified_patches import (
    NAG_KEY, QualifiedPatches, NAGPolicy, qualify, matches,
)


def _nag_module(name="custom_nodes.slrd.krea2_nag", api=1):
    mod = ModuleType(name)
    mod.API_VERSION = api

    def bind(cls):
        cls.__module__ = name
        setattr(mod, cls.__name__, cls)
        return cls

    @bind
    @dataclass(frozen=True)
    class NAGSettings:
        scale: float = 3.0
        tau: float = 2.5
        alpha: float = 0.25
        full: bool = True

        @property
        def identity(self):
            return self.scale == 0.0 or self.alpha == 0.0

        def describe(self):
            return f"scale={self.scale}"

    @bind
    class _PostInput:
        def __init__(self, owner):
            self.owner = owner

        def __call__(self, data):
            return data

    @bind
    class Krea2NAG:
        api = 1

        def __init__(self, settings, inner=None, stage="planner", negative_tokens=4):
            self.settings = settings
            self.inner = inner
            self.stage = stage
            self.post_input = _PostInput(self)
            self.negative = torch.zeros(1, negative_tokens, 32)
            self.negative_tokens = negative_tokens
            self.stats = SimpleNamespace(active_forwards=0, sol_positive_sparse=0,
                                         sol_negative_sparse=0, sol_unwitnessed=0)

        def regime(self, options):
            if self.settings.full:
                return None
            return bool(options["nag_on"])

    return mod


@pytest.fixture
def nag(monkeypatch):
    mod = _nag_module()
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return mod


def _options(owner, **trans):
    base = {"patches": {"post_input": [owner.post_input]}, NAG_KEY: owner}
    base.update(trans)
    return {"transformer_options": base}


def test_scale_locked_nag_qualifies_and_matches(nag):
    owner = nag.Krea2NAG(nag.NAGSettings())
    options = _options(owner)
    policy, reason = qualify(options)
    assert reason is None and policy.nag is not None
    assert policy.nag.owner is owner and policy.nag.post_input is owner.post_input
    assert matches(policy, options["transformer_options"])
    assert policy.nag.regime({}) is None


@pytest.mark.parametrize("mutation", [
    "foreign_post_input", "missing_owner", "second_post_input", "api", "module_name",
    "identity", "stage", "owner_mismatch",
])
def test_unverified_nag_installations_fail_closed(nag, monkeypatch, mutation):
    owner = nag.Krea2NAG(nag.NAGSettings())
    options = _options(owner)
    trans = options["transformer_options"]
    if mutation == "foreign_post_input":
        trans["patches"]["post_input"] = [lambda data: data]
    elif mutation == "missing_owner":
        del trans[NAG_KEY]
    elif mutation == "second_post_input":
        trans["patches"]["post_input"].append(lambda data: data)
    elif mutation == "api":
        monkeypatch.setattr(nag, "API_VERSION", 2)
    elif mutation == "module_name":
        other = _nag_module("custom_nodes.other.krea2_guidance")
        monkeypatch.setitem(sys.modules, other.__name__, other)
        owner = other.Krea2NAG(other.NAGSettings())
        options = _options(owner)
    elif mutation == "identity":
        owner = nag.Krea2NAG(nag.NAGSettings(scale=0.0))
        options = _options(owner)
    elif mutation == "stage":
        owner.stage = "standalone"
    elif mutation == "owner_mismatch":
        owner.post_input.owner = nag.Krea2NAG(nag.NAGSettings())
    policy, reason = qualify(options)
    assert policy is None and reason is not None
    assert "NAG" in reason or "external transformer patches" in reason


def test_nag_with_position_based_attention_patches_is_rejected(nag):
    owner = nag.Krea2NAG(nag.NAGSettings())
    options = _options(owner)
    options["transformer_options"]["patches"]["attn1_output_patch"] = [lambda out, extra: out]
    policy, reason = qualify(options)
    assert policy is None and "NAG combined with" in reason
    options = _options(owner)
    options["transformer_options"]["patches"]["attn1_patch"] = [lambda *a, **k: {}]
    policy, reason = qualify(options)
    assert policy is None and "NAG combined with" in reason


def test_matches_rejects_replaced_nag_state_after_qualification(nag):
    owner = nag.Krea2NAG(nag.NAGSettings())
    options = _options(owner)
    policy, _ = qualify(options)
    trans = options["transformer_options"]
    for change in ("settings", "owner", "removed", "post_input"):
        current = {**trans, "patches": dict(trans["patches"])}
        if change == "settings":
            owner_settings = owner.settings
            owner.settings = replace(owner.settings, scale=5.0)
            assert not matches(policy, current)
            owner.settings = owner_settings
            continue
        if change == "owner":
            current[NAG_KEY] = nag.Krea2NAG(nag.NAGSettings())
        elif change == "removed":
            current.pop(NAG_KEY)
        elif change == "post_input":
            current["patches"]["post_input"] = [nag.Krea2NAG(nag.NAGSettings()).post_input]
        assert not matches(policy, current), change
    # Without NAG qualification, a NAG installation never matches.
    plain, _ = qualify({"transformer_options": {}})
    assert not matches(plain, trans)
    assert matches(policy, trans)


# --- guidance-regime boundaries on the native adapter -----------------------

from native_components import tiny_model  # noqa: E402
from comfyui_spectrum_krea2.config import Config  # noqa: E402
from comfyui_spectrum_krea2.runtime import CURRENT, Session  # noqa: E402
from comfyui_spectrum_krea2.sampling import Binding  # noqa: E402


def _inputs(model):
    x = torch.randn(1, model.channels, 5, 7, dtype=model.dtype)
    return x, torch.full((1,), .7), torch.randn(1, 3, model.txtlayers * model.txtdim, dtype=model.dtype)


def _session(model, x, config):
    binding = Binding(config)
    session = Session(binding, binding.config, [-1., -.6, -.2, .2, .6], model, 'weights', x.shape[0],
                      tuple(x.shape[-2:]))
    session.weight_owner = SimpleNamespace(current_weight_patches_uuid='weights')
    session.active_step = 0
    session.nag_present = True
    return binding, session


def _call(model, binding, x, t, context, nag_on, run_nag=True):
    """A model call; the installed NAG input patch runs when NAG is guided."""
    from comfy.patcher_extension import WrapperExecutor
    from comfyui_spectrum_krea2.adapter import diffusion
    options = {'uuids': [uuid.UUID(int=1)], 'cond_or_uncond': [0], 'nag_on': nag_on}
    session = CURRENT.get()
    owner = session.patch_policy.nag.owner if session is not None else None

    def forward(*args, **kwargs):
        if run_nag and owner is not None and owner.regime(args[5]) is not False:
            owner.stats.active_forwards += 1
        return model._forward(*args, **kwargs)

    executor = WrapperExecutor.new_class_executor(forward, model, [partial(diffusion, binding)])
    return executor.execute(x, t, context, ref_latents=None, transformer_options=options)


def _policy(nag, model, full=False):
    owner = nag.Krea2NAG(nag.NAGSettings(full=full), inner=model)
    return QualifiedPatches(nag=NAGPolicy(owner, owner.settings, owner.post_input, model, owner.negative))


@pytest.mark.parametrize('flags, transition', [
    ((False, False, False, True, True), 3),  # the window opens at step 3
    ((True, True, True, True, True), None),  # constant regime: ordinary cadence
])
def test_nag_window_transition_starts_fresh_history(native, nag, monkeypatch, flags, transition):
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = _inputs(model)
    binding, session = _session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False,
                                                 extrapolation_guard_enabled=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _policy(nag, model)
    served = []
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step, flag in enumerate(flags):
                session.active_step = step
                before = session.counts['forecast']
                _call(model, binding, x, t, context, flag)
                served.append(session.counts['forecast'] > before)
                stream = next(iter(session.streams.values()))
                assert stream.nag_regime is flag
                if step == transition:
                    assert not served[-1]
                    assert len(stream.history.features) == 1 and stream.last_actual == step
    finally:
        CURRENT.reset(token)
    assert session.disabled_reason is None
    report = session.nag_report()
    if transition is None:
        # Forecasts are served from NAG-conditioned actual anchors.
        assert served[2] and report['nag_forecast'] == sum(served) > 0
        assert report['regime_resets'] == 0 and session.anchor_regime_start == 0
    else:
        # Step 2 forecasts within the unguided regime; the first guided step
        # is actual and cannot reuse unguided anchors.
        assert served[2] and not served[3] and report['nag_forecast'] == 0
        assert report['regime_resets'] == 1 and session.anchor_regime_start == transition
        assert session.reasons['NAG sigma-window transition'] == 1
    assert report['qualified'] and report['status'] == 'active'
    guided_actuals = sum(1 for step, flag in enumerate(flags) if flag and not served[step])
    assert report['nag_actual'] == report['nag_actual_expected'] == guided_actuals
    assert not model.last._forward_pre_hooks


def test_nag_transition_blocks_sa_pece_solver_skip(native, nag, monkeypatch):
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = _inputs(model)
    binding, session = _session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _policy(nag, model)
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            session.active_step = 0
            _call(model, binding, x, t, context, False)
            session.active_step, session.solver_skip, session.served_forecast = 1, True, False
            out = _call(model, binding, x, t, context, False)
            assert session.served_forecast and session.counts['pece_solver_skip'] == 1
            assert torch.count_nonzero(out) == 0
            actual = session.counts['actual']
            session.active_step, session.served_forecast = 2, False
            _call(model, binding, x, t, context, True)
            assert not session.served_forecast and session.counts['actual'] == actual + 1
            assert session.nag_regime is True and session.anchor_regime_start == 2
            session.active_step, session.served_forecast = 3, True
            with pytest.raises(RuntimeError, match='NAG sigma-window transition'):
                _call(model, binding, x, t, context, False)
    finally:
        session.solver_skip = False
        CURRENT.reset(token)


def test_nag_bound_to_another_model_runs_native(native, nag, monkeypatch):
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    other = tiny_model(native[0])
    x, t, context = _inputs(model)
    binding, session = _session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _policy(nag, other, full=True)
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            _call(model, binding, x, t, context, True)
    finally:
        CURRENT.reset(token)
    assert session.reasons['NAG is bound to another Krea 2 model'] == 1
    assert not session.streams


def test_unwitnessed_guided_evaluation_disables_forecasting(native, nag, monkeypatch):
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = _inputs(model)
    binding, session = _session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _policy(nag, model, full=True)
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            _call(model, binding, x, t, context, True)
            assert session.disabled_reason is None
            session.active_step = 1
            # A wrapper bypassed the NAG input patch of a guided evaluation.
            _call(model, binding, x, t, context, True, run_nag=False)
    finally:
        CURRENT.reset(token)
    assert session.disabled_reason == "NAG execution was not witnessed as configured"
    report = session.nag_report()
    assert report['nag_actual'] == 1 and report['nag_actual_expected'] == 2
    assert not session.streams


def test_guided_sa_pece_skip_is_counted_separately_from_feature_forecasts(native, nag, monkeypatch):
    import comfyui_spectrum_krea2.adapter as adapter
    model = tiny_model(native[0])
    x, t, context = _inputs(model)
    binding, session = _session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    session.patch_policy = _policy(nag, model, full=True)
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            _call(model, binding, x, t, context, True)
            session.active_step, session.solver_skip, session.served_forecast = 1, True, False
            _call(model, binding, x, t, context, True)
    finally:
        session.solver_skip = False
        CURRENT.reset(token)
    report = session.nag_report()
    assert session.counts['pece_solver_skip'] == 1
    assert report['nag_pece_solver_skip'] == 1 and report['nag_forecast'] == 0


# --- production Sol route predictor with NAG regimes on the native adapter ---

def _simulated_sol(monkeypatch, min_tokens):
    """Sol's runtime status API with counters a simulated execution advances."""
    pkg, mod = ModuleType("sol_h3"), ModuleType("sol_h3.krea2")
    settings = SimpleNamespace(tau=1.0, min_tokens=min_tokens, dense_evaluations=0, dense_layers=0)
    counters = {"actual_evaluations": 0, "sparse_calls": 0, "kernel_unavailable": False}
    override = lambda *a, **k: None
    override._sol_krea2_owner = object()
    override._sol_krea2_preprocess = False
    mod.spectrum_runtime_status = lambda o: ({"api": 1, "settings": settings, **counters}
                                             if o is override else None)
    pkg.krea2 = mod
    monkeypatch.setitem(sys.modules, "sol_h3", pkg)
    monkeypatch.setitem(sys.modules, "sol_h3.krea2", mod)
    return override, settings, counters


def _sol_call(model, binding, x, t, context, nag_on, counters, settings, partial=False):
    """One native call whose Sol/NAG counters follow Sol's per-context token threshold."""
    from comfy.patcher_extension import WrapperExecutor
    from comfyui_spectrum_krea2.adapter import diffusion
    options = {'uuids': [uuid.UUID(int=1)], 'cond_or_uncond': [0], 'nag_on': nag_on}
    owner = CURRENT.get().patch_policy.nag.owner
    image = ((x.shape[-2] + 1) // 2) * ((x.shape[-1] + 1) // 2)
    eligible = len(model.blocks) - settings.dense_layers

    def forward(*args, **kwargs):
        counters["actual_evaluations"] += 1
        positive = context.shape[1] + image >= settings.min_tokens
        if owner.regime(args[5]) is not False:
            owner.stats.active_forwards += 1
            negative = owner.negative_tokens + image >= settings.min_tokens
            calls = (1, 1) if partial else (eligible * positive, eligible * negative)
            owner.stats.sol_positive_sparse += calls[0]
            owner.stats.sol_negative_sparse += calls[1]
            counters["sparse_calls"] += sum(calls)
        else:
            counters["sparse_calls"] += eligible * positive
        return model._forward(*args, **kwargs)

    executor = WrapperExecutor.new_class_executor(forward, model, [partial_fn(diffusion, binding)])
    return executor.execute(x, t, context, ref_latents=None, transformer_options=options)


from functools import partial as partial_fn  # noqa: E402


@pytest.mark.parametrize("config", ["both", "positive_only", "negative_only", "dense"])
@pytest.mark.parametrize("flags", [(False, False, True, True, True), (True, True, False, False, False)],
                         ids=["activation", "deactivation"])
def test_production_route_predictor_follows_nag_regime_boundaries(native, nag, monkeypatch, config, flags):
    import comfyui_spectrum_krea2.adapter as adapter
    from comfyui_spectrum_krea2.qualified_patches import QualifiedPatches
    model = tiny_model(native[0])
    x, t, context = _inputs(model)  # 3 positive text tokens, 3 x 4 = 12 image tokens
    # (min_tokens, negative text tokens) -> per-context sparsity of a guided call.
    threshold, negative_tokens, guided_route, unguided_route = {
        "both": (10, 4, "sol", "sol"),
        "positive_only": (15, 2, "mixed:positive", "sol"),
        "negative_only": (16, 6, "mixed:negative", "dense"),
        "dense": (100, 6, "dense", "dense"),
    }[config]
    override, settings, counters = _simulated_sol(monkeypatch, threshold)
    # Only the CUDA/BF16 kernel gate is replaced; the token, regime and
    # per-context logic below is the production predictor.
    monkeypatch.setattr(QualifiedPatches, "sparse_kernel_supported", staticmethod(lambda x, model: True))
    monkeypatch.setattr(adapter, "matches", lambda policy, options: True)
    binding, session = _session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False,
                                                 extrapolation_guard_enabled=False))
    owner = nag.Krea2NAG(nag.NAGSettings(full=False), inner=model, negative_tokens=negative_tokens)
    session.patch_policy = QualifiedPatches(sol_override=override, nag=NAGPolicy(
        owner, owner.settings, owner.post_input, model, owner.negative))
    routes = []
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step, flag in enumerate(flags):
                session.active_step = step
                _sol_call(model, binding, x, t, context, flag, counters, settings)
                routes.append(next(iter(session.streams.values())).route)
    finally:
        CURRENT.reset(token)
    assert session.disabled_reason is None
    expected = [guided_route if flag else unguided_route for flag in flags]
    # The realized route of every actual matches the prediction for its regime.
    actual_steps = [i for i in range(len(flags)) if session.streams and routes[i] is not None]
    assert [routes[i] for i in actual_steps] == [expected[i] for i in actual_steps], (routes, expected)
    assert 'numerical attention route differed from the previous anchor' not in session.reasons
    assert 'partial Sol execution excluded from forecast anchors' not in session.reasons
    assert session.reasons['NAG sigma-window transition'] == 1
    report = session.nag_report()
    assert report['nag_actual'] == report['nag_actual_expected']


def test_partial_sol_execution_never_seeds_history_or_dense_anchors(native, nag, monkeypatch):
    import comfyui_spectrum_krea2.adapter as adapter
    from comfyui_spectrum_krea2.qualified_patches import QualifiedPatches
    model = tiny_model(native[0])
    x, t, context = _inputs(model)
    override, settings, counters = _simulated_sol(monkeypatch, 10)
    monkeypatch.setattr(QualifiedPatches, "sparse_kernel_supported", staticmethod(lambda x, model: True))
    monkeypatch.setattr(adapter, "matches", lambda policy, options: True)
    binding, session = _session(model, x, Config(preset='turbo', warmup=3, tail=1, bootstrap=False,
                                                 extrapolation_guard_enabled=False))
    owner = nag.Krea2NAG(nag.NAGSettings(full=True), inner=model, negative_tokens=4)
    session.patch_policy = QualifiedPatches(sol_override=override, nag=NAGPolicy(
        owner, owner.settings, owner.post_input, model, owner.negative))
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step in range(2):
                session.active_step = step
                _sol_call(model, binding, x, t, context, True, counters, settings)
            stream = next(iter(session.streams.values()))
            assert stream.route == "sol" and len(stream.history.features) == 2
            # One sparse call per context: the aggregate (2) equals a whole
            # context's worth (2 eligible blocks), but no context is complete.
            session.active_step = 2
            _sol_call(model, binding, x, t, context, True, counters, settings, partial=True)
            assert stream.route == "partial"
            assert not stream.history.features and stream.actual_anchors == 0
            assert session.anchor_regime_start == 3
            assert session.reasons['partial Sol execution excluded from forecast anchors'] == 1
            # The next step starts a new regime: it is actual, never a forecast.
            session.active_step = 3
            forecasts = session.counts['forecast']
            _sol_call(model, binding, x, t, context, True, counters, settings)
            assert session.counts['forecast'] == forecasts
            assert stream.route == "sol" and len(stream.history.features) == 1
    finally:
        CURRENT.reset(token)
    assert session.disabled_reason is None


@pytest.mark.parametrize("partial_correction", [False, True])
def test_partial_sol_pece_correction_cannot_seed_dense_output(native, nag, monkeypatch, partial_correction):
    """A corrected anchor from partial Sol execution starts no usable regime.

    Without the partial correction, the next solver-owned skip is served from
    the existing anchors (control). With it, anchor_regime_start moves past the
    corrected step, so SA dense output has no anchor at or before that step to
    extrapolate from, and the next predicted phase runs the model.
    """
    import comfyui_spectrum_krea2.adapter as adapter
    from comfyui_spectrum_krea2.qualified_patches import QualifiedPatches
    model = tiny_model(native[0])
    x, t, context = _inputs(model)
    override, settings, counters = _simulated_sol(monkeypatch, 10)  # both contexts sparse
    monkeypatch.setattr(QualifiedPatches, "sparse_kernel_supported", staticmethod(lambda x, model: True))
    monkeypatch.setattr(adapter, 'matches', lambda policy, options: True)
    binding, session = _session(model, x, Config(preset='turbo', warmup=2, tail=1, bootstrap=False))
    owner = nag.Krea2NAG(nag.NAGSettings(full=True), inner=model, negative_tokens=4)
    session.patch_policy = QualifiedPatches(sol_override=override, nag=NAGPolicy(
        owner, owner.settings, owner.post_input, model, owner.negative))
    token = CURRENT.set(session)
    try:
        with torch.no_grad():
            for step in (0, 1):
                session.active_step = step
                _sol_call(model, binding, x, t, context, True, counters, settings)
            assert session.attention_route == "sol" and session.anchor_regime_start == 0
            # Native PECE correction of step 1.
            session.active_step, session.correction_step = None, 1
            _sol_call(model, binding, x, t, context, True, counters, settings, partial=partial_correction)
            session.correction_step = None
            actual = session.counts['actual']
            # Solver-owned skip of the next predicted phase.
            session.active_step, session.solver_skip, session.served_forecast = 2, True, False
            _sol_call(model, binding, x, t, context, True, counters, settings)
    finally:
        session.solver_skip = False
        CURRENT.reset(token)
    assert session.disabled_reason is None
    if partial_correction:
        assert session.reasons['partial Sol execution excluded from forecast anchors'] == 1
        # No anchor at or before the corrected step may define dense output.
        assert session.anchor_regime_start == 2
        # The next necessary actual evaluation happens instead of a skip.
        assert not session.served_forecast and session.counts['pece_solver_skip'] == 0
        assert session.counts['actual'] == actual + 1
        assert session.attention_route == "sol"
    else:
        assert session.anchor_regime_start == 0
        assert session.served_forecast and session.counts['pece_solver_skip'] == 1
        assert session.counts['actual'] == actual


def test_nag_explicit_attention_override_is_pinned(nag):
    owner = nag.Krea2NAG(nag.NAGSettings())
    override = lambda fn, *args, **kwargs: fn(*args, **kwargs)
    other = lambda fn, *args, **kwargs: fn(*args, **kwargs)
    nag.attention_override_supported = lambda selected: selected is override
    options = _options(owner, optimized_attention_override=override)
    policy, reason = qualify(options)
    assert reason is None and policy.nag.attention_override is override
    assert matches(policy, options["transformer_options"])
    assert not matches(policy, {**options["transformer_options"], "optimized_attention_override": other})
    assert not matches(policy, {**options["transformer_options"], "optimized_attention_override": None})
    policy, reason = qualify(_options(owner, optimized_attention_override=other))
    assert policy is None and "unverified Krea 2 NAG attention override" in reason
