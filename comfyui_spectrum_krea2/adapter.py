# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 xmarre
# Native output reconstruction adapted from ComfyUI, Copyright (C) 2024 Comfy.
"""Native Krea 2 capture and current-timestep projection, without a second DiT."""
import contextvars
import torch
from .compat import native_model, verified
from .forecast import ForecastUnavailable, ForecastNonfinite
from .runtime import CURRENT, UNOBSERVED
from .qualified_patches import matches, realized_route, nag_context_counts, DiffAidGainUnavailable

MODE_EXPLORER_DEFERRED_PROBES = True

CAPTURE = contextvars.ContextVar("spectrum_krea2_capture", default=None)


def call_contract(session, inner, x, context, ref_latents, options, kwargs):
    if inner is not session.model or not native_model(inner):
        return "model identity changed"
    if (getattr(inner, "diffusion_graphs", False) and not options.get("patches")
            and "optimized_attention_override" not in options):
        return "diffusion graph replay is not qualified for forecasting"
    if torch.is_grad_enabled():
        return "gradient-enabled execution"
    if not torch.is_tensor(x) or x.ndim not in (4, 5) or (x.ndim == 5 and x.shape[2] != 1):
        return "unsupported latent layout"
    if tuple(x.shape[-2:]) != session.spatial:
        return "spatial layout differs from the sampler latent"
    ids, branches = options.get("uuids"), options.get("cond_or_uncond")
    if not ids or not branches or len(ids) != len(branches) or len(set(ids)) != len(ids):
        return "missing or ambiguous conditioning identity"
    if x.shape[0] != session.batch * len(ids):
        return "conditioning batch packing changed"
    if not torch.is_tensor(context) or context.ndim != 3 or context.shape[0] != x.shape[0]:
        return "conditioning layout changed"
    if context.shape[2] != inner.txtlayers * inner.txtdim:
        return "conditioning encoder is incompatible"
    if not matches(session.patch_policy, options):
        return "external transformer modifications are active"
    nag = getattr(session.patch_policy, "nag", None)
    if nag is not None and nag.inner is not inner:
        return "NAG is bound to another Krea 2 model"
    if kwargs.get("control") is not None:
        return "control conditioning is active"
    unknown = set(kwargs) - {"control", "ref_latents_method"}
    if unknown:
        return "unverified model inputs: " + ", ".join(sorted(unknown))
    method = kwargs.get("ref_latents_method", inner.default_ref_method)
    if ref_latents and method not in {None, "index", "index_timestep_zero"}:
        return "unverified reference-image modulation"
    if inner.last._forward_hooks or inner.last._forward_pre_hooks:
        return "external or concurrent final-layer hooks are active"
    return None


def stream_key(x, context, refs, options, kwargs, inner):
    # ComfyUI UUIDs identify the immutable processed conditions for this invocation.
    # Shape, packing order, dtype/device and reference layout complete that identity.
    layout = lambda t: (tuple(t.shape), t.dtype, t.device)
    return (tuple(options["uuids"]), tuple(options["cond_or_uncond"]), layout(x), layout(context),
            tuple(layout(r) for r in refs or []), kwargs.get("ref_latents_method", inner.default_ref_method))


def diffaid_skip_transition(session, options, x):
    """Return (changed, reason) for a solver-owned skip at this evaluation.

    ``changed`` is true when Diff-Aid's gain differs from the gain of the
    latest actual evaluation. ``reason`` is set when it cannot be reproduced.
    """
    policy = session.patch_policy
    if policy is None or policy.diffaid_window is None:
        return False, None
    try:
        regime = policy.diffaid_regime(options, x)
    except DiffAidGainUnavailable as exc:
        return False, str(exc)
    return session.diffaid_regime is UNOBSERVED or session.diffaid_regime != regime, None


def enter_diffaid_regime(session, stream, options, x, step):
    """Discard history across a Diff-Aid gain change; record the new gain."""
    regime = session.patch_policy.diffaid_regime(options, x) if session.patch_policy is not None else None
    stream_changed = stream.diffaid_regime is not UNOBSERVED and stream.diffaid_regime != regime
    global_changed = session.diffaid_regime is not UNOBSERVED and session.diffaid_regime != regime
    if regime is not None and (global_changed or session.diffaid_regime is UNOBSERVED):
        session.note_diffaid_gain(step, regime)
    if stream_changed:
        stream.history.clear()
        stream.last_actual = -1
        stream.actual_anchors = 0
    if global_changed or stream_changed:
        # The SA solver's dense-output anchors are global, not per stream.
        # A new conditioning stream at the window boundary still requires
        # invalidating the old regime's dense-output anchors.
        session.anchor_regime_start = max(session.anchor_regime_start, step)
        session.reason("Diff-Aid sigma-window transition")
    stream.diffaid_regime = regime
    session.diffaid_regime = regime


def nag_skip_transition(session, options):
    """Return (changed, reason) for a solver-owned skip under NAG."""
    nag = getattr(session.patch_policy, "nag", None)
    if nag is None:
        return False, None
    try:
        regime = nag.regime(options)
    except RuntimeError as exc:
        return False, str(exc)
    if regime is None:
        return False, None
    return session.nag_regime is UNOBSERVED or session.nag_regime != regime, None


def nag_guided(policy, options):
    """Whether this evaluation runs NAG (raises if its regime is unavailable)."""
    nag = getattr(policy, "nag", None)
    return nag is not None and nag.regime(options) is not False


def predicted_phase(policy, x, context, refs, inner, guided, options=None):
    """Route prediction for the evaluation's actual guidance regime."""
    spark = getattr(policy, "spark", None)
    # A CUDA graph cannot run the grouping planner (eigh synchronizes).
    # Never forecast across a capture boundary on the basis of an old anchor.
    if spark is not None and x is not None and x.device.type == "cuda":
        import torch
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                return None
    base = spark.phase(options or {}) if spark is not None else "native"
    nag = getattr(policy, "nag", None)
    if guided and base is not None and nag is not None:
        partition_phase = getattr(nag.owner, "spark_partition_phase", None)
        if callable(partition_phase):
            h, w = x.shape[-2:]
            tokens = ((h + inner.patch - 1) // inner.patch) * ((w + inner.patch - 1) // inner.patch)
            try:
                mask = partition_phase(options or {}, tokens, x.device, context.dtype)
            except RuntimeError:
                return None
            if mask is not None:
                # The experimental execution needs the per-block witness
                # contract; older companion versions cannot establish it.
                if any(route not in ("native", "dense", "spark") for route in mask):
                    return None
                # A non-partitioned native Spark call has no dispatch witness.
                # If it could be sparse, do not forecast on a mixed route.
                if (spark is not None and base == "spark-window" and x.device.type == "cuda"
                        and "native" in mask):
                    return None
                return ("asag-spark-partitions", base, mask)
    if spark is not None:
        return base
    if nag is None:
        return policy.phase(x, context, refs, inner)
    return policy.phase(x, context, refs, inner, guided=guided)


def spark_partition_witness(policy, phase):
    if not isinstance(phase, tuple) or phase[0] != "asag-spark-partitions":
        return None
    return policy.nag.owner.spark_partition_witness()


def spark_partition_matches(policy, phase, before):
    if before is None:
        return True
    after = spark_partition_witness(policy, phase)
    if len(before) != 5 or len(after) != 5:
        return False
    evaluations, plan, expected, actual, realized = after
    return (evaluations == before[0] + 1 and plan == phase[2] and realized == plan
            and expected - before[2] == actual - before[3] == plan.count("spark"))


def context_deltas(before, after):
    if before is None or after is None:
        return None
    return tuple(b - a for a, b in zip(before, after))


def enter_nag_regime(session, stream, options, step):
    """Discard history across a NAG sigma-window boundary.

    Returns True when this evaluation is NAG-guided. Inside the window the
    NAG-guided operator is a fixed function of the sampling state; across its
    boundary no retained anchor predicts the other operator.
    """
    nag = getattr(session.patch_policy, "nag", None)
    if nag is None:
        return False
    regime = nag.regime(options)
    if regime is None:
        return True
    stream_changed = stream.nag_regime is not UNOBSERVED and stream.nag_regime != regime
    global_changed = session.nag_regime is not UNOBSERVED and session.nag_regime != regime
    if stream_changed:
        stream.history.clear()
        stream.last_actual = -1
        stream.actual_anchors = 0
    if global_changed or stream_changed:
        # SA dense-output anchors are shared by all streams.
        session.anchor_regime_start = max(session.anchor_regime_start, step)
        session.reason("NAG sigma-window transition")
        session.counts["nag_regime_reset"] += 1
    stream.nag_regime = regime
    session.nag_regime = regime
    return bool(regime)


def note_route(session, step, kind, realized):
    """Record a realized route; exclude a step whose branches mixed routes.

    SA combines the CFG branches of one evaluation into a single anchor. If
    the branches ran on different attention routes, that anchor belongs to
    neither regime: the next step starts a new one and must be actual.
    """
    routes = session.step_routes.setdefault((step, kind), set())
    routes.add(realized)
    if len(routes) > 1:
        session.anchor_regime_start = max(session.anchor_regime_start, step + 1)
        session.reason("mixed attention routes within one evaluation")
    session.attention_route = realized


def project(inner, feature, timesteps, x):
    from comfy.ldm.flux.layers import timestep_embedding
    if not verified(timestep_embedding, "native.timestep_embedding"):
        raise ForecastUnavailable("native timestep embedding contract changed")
    # The native LastLayer is tokenwise: dropping text/reference rows before it
    # preserves image-row math and avoids projecting tokens that are discarded.
    t = inner.tmlp(timestep_embedding(timesteps, inner.tdim).unsqueeze(1).to(feature.dtype))
    out = inner.last(feature, t)
    patch = inner.patch
    h, w = x.shape[-2:]
    hp, wp = (h + patch - 1) // patch, (w + patch - 1) // patch
    b = x.shape[0]
    out = out.reshape(b, hp, wp, inner.channels, patch, patch)
    out = out.permute(0, 3, 1, 4, 2, 5).reshape(b, inner.channels, hp * patch, wp * patch)
    out = out[:, :, :h, :w]
    if x.ndim == 5:
        out = out.unsqueeze(2)
    if not bool(torch.isfinite(out).all()):
        raise ForecastNonfinite("nonfinite native projection of predicted features")
    return out


def diffusion(binding, executor, x, timesteps, context, attention_mask=None,
              ref_latents=None, transformer_options=None, **kwargs):
    options = transformer_options if transformer_options is not None else {}
    session = CURRENT.get()
    def native():
        if session is not None and session.binding is binding and session.patch_policy is not None:
            mode = getattr(session.patch_policy, "mode_explorer", None)
            if mode is not None and mode.prepare_native is not None and matches(session.patch_policy, options):
                mode.prepare_native(options)
        nag = (getattr(session.patch_policy, "nag", None)
               if session is not None and session.binding is binding else None)
        witnessed = nag.owner.stats.active_forwards if nag is not None else 0
        result = executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)
        if session is not None and session.binding is binding:
            session.counts["actual"] += 1
            if nag is not None:
                expected = nag.regime(options) is not False
                ran = nag.owner.stats.active_forwards - witnessed
                session.counts["nag_actual_expected"] += int(expected)
                session.counts["nag_actual"] += ran
                if ran != int(expected):
                    # A guided evaluation whose NAG input patch did not run (or
                    # an unexpected one) must never anchor guided forecasts.
                    session.disable("NAG execution was not witnessed as configured")
            session.note_decision("actual", options)
        return result
    if session is None or session.binding is not binding:
        return native()
    if session.native_only:
        # Native-only is an exact denoiser bypass, not merely a "no forecast"
        # decision: avoid installing the final-layer capture hook and retaining
        # potentially gigabytes of unused predictor history.
        return native()
    if session.solver_skip and session.active_step is not None and session.disabled_reason is None:
        # A solver-owned skip must satisfy the same live contract as an
        # ordinary forecast. In particular, re-check patches, conditioning,
        # model/weight ownership, and attention scope before skipping DiT.
        inner = executor.class_obj
        reason = call_contract(session, inner, x, context, ref_latents, options, kwargs)
        if session.weight_owner.current_weight_patches_uuid != session.weight_identity:
            reason = "active weight patches changed"
        skip_phase = "native"
        if reason is None and session.patch_policy is not None:
            try:
                skip_guided = nag_guided(session.patch_policy, options)
            except RuntimeError as exc:
                reason = "NAG regime unavailable: " + str(exc)
            else:
                skip_phase = predicted_phase(session.patch_policy, x, context, ref_latents, inner, skip_guided, options)
                if skip_phase is None:
                    reason = "qualified attention route was unavailable"
        regime_changed = False
        transition = "Diff-Aid sigma-window transition"
        if reason is None:
            regime_changed, reason = diffaid_skip_transition(session, options, x)
        if reason is None and not regime_changed:
            nag_changed, reason = nag_skip_transition(session, options)
            if nag_changed:
                regime_changed, transition = True, "NAG sigma-window transition"
        if (reason is None and not regime_changed and session.attention_route is not None
                and skip_phase != session.attention_route):
            # The skip would extrapolate anchors evaluated under another
            # attention backend, e.g. the first sparse step after Sol's dense
            # warmup. The first evaluation of the new route must be actual.
            regime_changed, transition = True, "numerical attention backend transition"
        if regime_changed and session.served_forecast:
            # A prior CFG branch at this step already emitted a placeholder.
            # It cannot be undone, so refuse a mixed skipped/native result.
            raise RuntimeError("SA-PECE partial predicted-phase skip: " + transition)
        if reason:
            # One CFG branch may already have been skipped. We cannot undo
            # its placeholder, so abort rather than mix skipped/native branch
            # outputs and silently pass an inconsistent denoised prediction.
            if session.served_forecast:
                raise RuntimeError(
                    "SA-PECE partial predicted-phase skip: " + reason
                )
            session.disable("SA-PECE skip qualification changed: " + reason)
            return native()
        if regime_changed:
            # All separate CFG branches in this predicted-phase step must
            # evaluate the real model. After the first branch the session-wide
            # regime already equals the new gain; checking only that value
            # would otherwise skip subsequent branches.
            session.force_native_step = session.active_step
        if (session.active_step > 0 and session.anchor_regime_start == session.active_step
                and session.force_native_step != session.active_step):
            # A regime starting at this step (e.g. after a mixed-route
            # anchor) needs an actual anchor before any skip.
            session.force_native_step = session.active_step
        if session.force_native_step != session.active_step:
            # Active-PECE predicted phase is owned by the solver: the adapter
            # will replace this placeholder with exact-correction-anchor output.
            session.counts["forecast"] += 1
            session.counts["pece_solver_skip"] += 1
            nag = getattr(session.patch_policy, "nag", None)
            if nag is not None and nag.regime(options) is not False:
                # A solver-owned skip of a guided predicted phase, not a
                # feature forecast: reported separately from nag_forecast.
                session.counts["nag_pece_solver_skip"] += 1
            session.note_decision("pece_skip", options)
            session.served_forecast = True
            return torch.zeros_like(x)
    inner = executor.class_obj
    if session.disabled_reason or session.active_step is None:
        if session.correction_step is None or session.disabled_reason or session.patch_policy is None:
            return native()
        # A native PECE correction replaces its step's anchor in SA history.
        # Track the route it realizes so dense output never mixes routes.
        try:
            correction_guided = nag_guided(session.patch_policy, options)
        except RuntimeError as exc:
            session.disable("NAG regime unavailable: " + str(exc))
            return native()
        correction_nag = getattr(session.patch_policy, "nag", None)
        if (getattr(session.patch_policy, "spark", None) is not None
                or getattr(getattr(getattr(correction_nag, "owner", None), "asag", None),
                           "execution", None) == "partitioned_spark"):
            if not matches(session.patch_policy, options):
                session.disable("Spark-Attn dispatcher changed during correction")
                return native()
            correction_phase = predicted_phase(session.patch_policy, x, context, ref_latents, inner, correction_guided, options)
            if correction_phase is None:
                session.disable("Spark-Attn sigma window unavailable during correction")
                return native()
        else:
            correction_phase = "native"
        before_sol = session.patch_policy.sol_status()
        before_contexts = nag_context_counts(session.patch_policy)
        before_spark = spark_partition_witness(session.patch_policy, correction_phase)
        output = native()
        if not spark_partition_matches(session.patch_policy, correction_phase, before_spark):
            session.anchor_regime_start = max(session.anchor_regime_start, session.correction_step + 1)
            session.disable("ASAG Spark partition execution differed from the predicted correction route")
            return output
        after_sol = session.patch_policy.sol_status()
        if before_sol is None:
            realized = correction_phase
        elif (after_sol is None or
                after_sol["actual_evaluations"] != before_sol["actual_evaluations"] + 1):
            session.disable("Sol-Krea2 native execution was not witnessed")
            return output
        else:
            realized = realized_route(
                session.patch_policy, before_sol, after_sol, executor.class_obj, correction_guided,
                context_deltas(before_contexts, nag_context_counts(session.patch_policy)))
        if realized == "partial":
            # This corrected anchor belongs to no route; no dense output may use it.
            session.anchor_regime_start = max(session.anchor_regime_start, session.correction_step + 1)
            session.reason("partial Sol execution excluded from forecast anchors")
        elif session.attention_route is not None and realized != session.attention_route:
            session.anchor_regime_start = max(session.anchor_regime_start, session.correction_step)
            session.reason("numerical attention backend transition")
        note_route(session, session.correction_step, "correction", realized)
        return output
    reason = call_contract(session, inner, x, context, ref_latents, options, kwargs)
    # Weight identity is read from the active native BaseModel, never a stale clone.
    # The parent is supplied by the sampler rather than modifying the model object.
    if session.weight_owner.current_weight_patches_uuid != session.weight_identity:
        reason = "active weight patches changed"
    if reason:
        if getattr(session.patch_policy, "spark", None) is not None:
            session.disable(reason)
        else:
            session.reason(reason)
        session.streams.clear()
        return native()
    key = stream_key(x, context, ref_latents, options, kwargs, inner)
    stream = session.stream(key)
    if stream is None:
        return native()
    step = session.active_step
    policy = session.patch_policy
    try:
        guided = nag_guided(policy, options)
    except RuntimeError as exc:
        session.disable("NAG regime unavailable: " + str(exc))
        return native()
    phase = predicted_phase(policy, x, context, ref_latents, inner, guided, options) if policy is not None else "native"
    if phase is None:
        session.disable("qualified attention route was unavailable")
        return native()
    planned_transition = stream.route is not None and stream.route != phase
    if planned_transition:
        stream.history.clear()
        stream.last_actual = -1
        stream.actual_anchors = 0
        session.reason("numerical attention backend transition")
    if (session.attention_route is not None and session.attention_route != phase
            or planned_transition):
        # SA dense-output anchors are shared by all streams.
        session.anchor_regime_start = max(session.anchor_regime_start, step)
    if stream.last_step >= step:
        stream.history.clear()
        session.reason("repeated branch evaluation at one outer step")
    try:
        enter_diffaid_regime(session, stream, options, x, step)
    except DiffAidGainUnavailable as exc:
        session.disable(str(exc))
        return native()
    try:
        guided_regime = enter_nag_regime(session, stream, options, step)
    except RuntimeError as exc:
        session.disable("NAG regime unavailable: " + str(exc))
        return native()
    mode = session.forecast_mode(stream)
    if step > 0 and (session.anchor_regime_start == step or
                     session.force_native_step == step):
        # Every branch at the first step of a regime is actual, also a stream
        # whose retained gain or route already matches: solver dense output
        # needs an actual anchor evaluated in the current regime.
        mode = None
    if mode is not None:
        prediction = None
        try:
            dtype = stream.history.features[-1].dtype
            if mode == "bootstrap":
                prediction = stream.history.predict_hold(x.device, dtype)
            else:
                prediction = stream.history.predict(session.coordinates[step], x.device, dtype)
            output = project(inner, prediction, timesteps, x)
        except (ForecastUnavailable, RuntimeError) as exc:
            # Retry only forecast-owned work. Errors from the native denoiser
            # below are allowed to propagate unchanged.
            session.reason("forecast rejected: " + str(exc))
            session.note_decision("forecast_rejected", options, str(exc))
            prediction = None
            # A horizon/fit precondition miss does not invalidate real anchors.
            # Keeping them lets the next actual call build enough fit span.
            if not isinstance(exc, ForecastUnavailable) or isinstance(exc, ForecastNonfinite):
                stream.history.clear()
        else:
            stream.last_step = step
            session.counts["forecast"] += 1
            session.counts["nag_forecast"] += int(guided_regime)
            session.note_decision(mode, options, stream=stream)
            session.served_forecast = True
            if mode == "bootstrap":
                session.counts["bootstrap"] += 1
            return output

    capture_id = object()
    captured = []
    capture_error = []
    image_tokens = ((x.shape[-2] + inner.patch - 1) // inner.patch) * ((x.shape[-1] + inner.patch - 1) // inner.patch)
    text_tokens = context.shape[1]

    def capture(module, args):
        if CAPTURE.get() is not capture_id:
            return
        try:
            feature = args[0][:, text_tokens:text_tokens + image_tokens]
            # No alias to the joint sequence or native live tensor survives.
            captured.append(feature.detach().clone(memory_format=torch.contiguous_format))
        except RuntimeError as exc:
            capture_error.append(str(exc))
        return None

    before_sol = policy.sol_status() if policy is not None else None
    before_contexts = nag_context_counts(policy)
    before_spark = spark_partition_witness(policy, phase)
    token = CAPTURE.set(capture_id)
    handle = None
    try:
        handle = inner.last.register_forward_pre_hook(capture)
        output = native()
    finally:
        if handle is not None:
            handle.remove()
        CAPTURE.reset(token)
    stream.last_step = step
    if not spark_partition_matches(policy, phase, before_spark):
        stream.history.clear()
        session.anchor_regime_start = max(session.anchor_regime_start, step + 1)
        session.disable("ASAG Spark partition execution differed from the predicted route")
        return output
    if before_sol is not None:
        after_sol = policy.sol_status()
        if (after_sol is None or
                after_sol["actual_evaluations"] != before_sol["actual_evaluations"] + 1):
            session.disable("Sol-Krea2 native execution was not witnessed")
            stream.history.clear()
            return output
        realized = realized_route(policy, before_sol, after_sol, inner, guided,
                                  context_deltas(before_contexts, nag_context_counts(policy)))
    else:
        realized = phase
    if realized == "partial":
        # Incomplete or unexpected sparse execution matches no route. It must
        # neither enter nor seed forecast history, nor anchor SA dense output;
        # the next step is the first of a new regime and runs natively.
        stream.history.clear()
        stream.last_actual = -1
        stream.actual_anchors = 0
        stream.route = realized
        session.anchor_regime_start = max(session.anchor_regime_start, step + 1)
        session.reason("partial Sol execution excluded from forecast anchors")
        note_route(session, step, "predictor", realized)
        return output
    # The preflight already invalidated history when it predicted a route
    # change. Compare a witnessed actual against that prediction; do not
    # invalidate or report the same dense-to-sparse transition twice.
    if realized != phase or (
            not planned_transition and stream.route is not None and stream.route != realized):
        stream.history.clear()
        stream.last_actual = -1
        stream.actual_anchors = 0
        session.reason("numerical attention route differed from the previous anchor")
        if not session.served_forecast:
            session.anchor_regime_start = max(session.anchor_regime_start, step)
    stream.route = realized
    note_route(session, step, "predictor", realized)
    if len(captured) == 1 and not capture_error:
        try:
            session.observe(stream, captured[0])
            mode_policy = getattr(policy, "mode_explorer", None)
            if (mode_policy is not None and mode_policy.feature_attempted is not None
                    and (session.config.debug or getattr(mode_policy.settings, "diagnostics", False))):
                stream.feature_attempted_anchors.intersection_update(stream.history.coordinates)
                if (mode_policy.feature_attempted(options)
                        and stream.history.coordinates
                        and stream.history.coordinates[-1] == session.coordinates[step]):
                    stream.feature_attempted_anchors.add(session.coordinates[step])
        except (ForecastUnavailable, RuntimeError) as exc:
            session.reason("history capture rejected: " + str(exc))
            stream.history.clear()
    else:
        session.reason("native final-layer capture unavailable")
        stream.history.clear()
    return output
