# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 xmarre
"""Narrow, runtime-verified Krea 2 attention-patch interoperability.

Only the reviewed Sol-Krea2, Krea2 Diff-Aid, ModeExplorer and Scale-Locked
Krea 2 NAG implementations are eligible.
Unknown patches, wrapper owners and model-function decorators fail closed.
"""
from dataclasses import dataclass
import math
import sys

import torch

from .spark_attention import spark_policy, sparse_provider, SparkPolicy

CONTRACT_REVISION = "qualified-krea2-v5"
SOL_KEY = "sol_krea2_sparse_attention_v1"
MODE_EXPLORER_KEY = "mode_explorer_krea2"
SPECTRUM_KEY = "spectrum_krea2"
DIFFAID_WRAPPER = "diffaid_krea2_text_residual"
KJ_PREVIEW_KEY = "kj_preview_override"
# Scale-Locked Krea 2 Normalized Attention Guidance (krea2_nag.py, API 1).
NAG_KEY = "krea2_nag_v1"
# KJNodes Model Preview Override is an OUTER_SAMPLE observer, not a
# denoiser or sampler replacement. Once the native sampler wrapper is entered,
# validate its *effective* solver, patches, conditioning and per-step callback
# ordering. Neither KJNodes' release nor its callback implementation is part
# of that contract. The stable wrapper registration key identifies this
# optional observer; unknown keys and all denoiser wrappers remain excluded.


def _registered_type(value, name):
    cls = type(value)
    module = sys.modules.get(cls.__module__)
    return cls.__name__ == name and getattr(module, name, None) is cls


def _wrappers(options):
    found = options.get("wrappers", {})
    if not isinstance(found, dict):
        return None
    return found


def _entries(mapping):
    for kind, entries in mapping.items():
        if not isinstance(entries, dict):
            raise ValueError("malformed wrapper group")
        for key, value in entries.items():
            if not isinstance(value, (list, tuple)):
                raise ValueError("malformed wrapper list")
            yield kind, key, value


def _diffaid_window(config):
    """Validated (start, end, ramp), or None for an invalid window."""
    try:
        window = tuple(float(getattr(config, name))
                       for name in ("sigma_start", "sigma_end", "sigma_ramp"))
    except (AttributeError, TypeError, ValueError):
        return None
    start, end, ramp = window
    if (not all(math.isfinite(v) for v in window) or
            not 0.0 <= start <= end <= 1.0 or ramp < 0.0):
        return None
    return window


class DiffAidGainUnavailable(RuntimeError):
    """Diff-Aid's sigma-window gain for an evaluation cannot be reproduced."""


@dataclass(frozen=True)
class DiffAidWindow:
    """Reproduces Diff-Aid's own per-evaluation sigma-window gain.

    Diff-Aid multiplies its modulation by ``_sigma_window_gain`` of the
    normalized sigma that its SharedTimestepWrapper injected into the
    transformer options of the same evaluation. Inside one constant gain the
    patched operator is a fixed function, so forecast history is valid. A gain
    change is a discontinuous operator change, so the caller treats it as a
    regime boundary that requires fresh actual anchors.
    """
    owner: object
    config: object
    window: tuple
    state_key: str
    coerce: object
    gain: object

    def regime(self, options, x):
        if self.owner.config is not self.config or _diffaid_window(self.config) != self.window:
            raise DiffAidGainUnavailable("Diff-Aid sigma-window configuration changed")
        # Same lookup order as Diff-Aid's _compute_alpha.
        normalized = options.get("normalized_sigma", None)
        if normalized is None:
            state = options.get(self.state_key, {}) or {}
            normalized = state.get("normalized_sigma", None)
        if normalized is None:
            normalized = 1.0
        # Diff-Aid casts the normalized sigma to the dtype of the hidden state
        # it modulates before the float32 window comparison. Krea 2's text
        # residual and text K/V use the DiT input dtype. The rounding and the
        # comparison are device-independent, so evaluate them on the CPU.
        try:
            sigma = self.coerce(normalized, x.shape[0], "cpu", x.dtype)
            gain = self.gain(sigma, self.window[0], self.window[1], self.window[2])
        except (TypeError, ValueError, RuntimeError) as exc:
            raise DiffAidGainUnavailable("Diff-Aid sigma-window gain failed: " + str(exc)) from exc
        values = tuple(float(v) for v in gain.reshape(-1).tolist())
        if len(values) != x.shape[0] or not all(math.isfinite(v) for v in values):
            raise DiffAidGainUnavailable("Diff-Aid sigma-window gain is malformed")
        # Conditioning groups pack different batch sizes. Equal per-row gains
        # are one regime regardless of packing; keep genuine per-row differences.
        return values if len(set(values)) > 1 else values[:1]


def _diffaid_gain_contract(owner, config, window):
    """Bind Diff-Aid's own gain helpers from the module of its verified owner."""
    module = sys.modules.get(type(owner).__module__)
    state_key = getattr(module, "STATE_KEY", None)
    coerce = getattr(module, "_coerce_batch_value", None)
    gain = getattr(module, "_sigma_window_gain", None)
    if type(state_key) is not str or not callable(coerce) or not callable(gain):
        return None
    return DiffAidWindow(owner, config, window, state_key, coerce, gain)



@dataclass(frozen=True)
class ModeExplorerPolicy:
    sampler: object
    diffusion: object
    hook: object
    settings: object
    prepare_native: object = None
    guidance_pending: object = None
    feature_attempted: object = None

    def guides(self, sigma, step, batch, stage):
        """Conservative *possible* attention intervention regime for an outer step.

        The sequential reference budget is an upper bound on native guided
        evaluations. Force these steps to be real; rebuild forecast history
        when crossing to the ordinary operator. Even a gated-out shift must
        not cause forecaster history to mix the two regimes.
        """
        cfg = self.settings
        if (stage == "highres" or cfg.feature == "native" or cfg.strength == 0
                or not math.isfinite(sigma) or not cfg.min_sigma <= sigma <= 1.00001):
            return False
        if batch == 1:
            return cfg.operation != "batch" and step < cfg.reference_budget
        return cfg.operation != "sequential"


def _mode_explorer_contract(entries, patches):
    found = {(kind, key): values for kind, key, values in entries if key == MODE_EXPLORER_KEY}
    hook = patches.get("attn1_output_patch", ())
    if not found and not hook:
        return None
    if (set(found) != {("sampler_sample", MODE_EXPLORER_KEY),
                       ("diffusion_model", MODE_EXPLORER_KEY)}
            or any(len(v) != 1 for v in found.values()) or len(hook) != 1):
        return None
    sampler = found[("sampler_sample", MODE_EXPLORER_KEY)][0]
    diffusion = found[("diffusion_model", MODE_EXPLORER_KEY)][0]
    module = sys.modules.get(type(sampler).__module__)
    if (module is None or not module.__name__.endswith("mode_explorer.runtime")
            or type(sampler) is not getattr(module, "SamplerWrapper", None)
            or diffusion is not getattr(module, "diffusion_wrapper", None)
            or hook[0] is not getattr(module, "attention_feature", None)):
        return None
    settings = getattr(sampler, "settings", None)
    if type(settings) is not getattr(module, "Settings", None):
        return None
    # Settings is frozen and validates its own argument ranges.
    prepare = getattr(module, "prepare_native_options", None)
    pending = getattr(module, "guidance_pending", None)
    attempted = getattr(module, "native_feature_attempted", None)
    return ModeExplorerPolicy(sampler, diffusion, hook[0], settings,
                              prepare if callable(prepare) else None,
                              pending if callable(pending) else None,
                              attempted if callable(attempted) else None)


@dataclass(frozen=True)
class NAGPolicy:
    """A verified Krea 2 NAG installation of one sampler invocation.

    The owner's settings are a frozen dataclass and its negative conditioning
    tensor is fixed at installation, so the guided operator only changes at
    the sigma-window boundary that ``regime`` reports.
    """
    owner: object
    settings: object
    post_input: object
    inner: object
    # The private negative-conditioning snapshot of this installation.
    negative: object = None
    attention_override: object = None

    def regime(self, options):
        """NAG on/off for the NEXT evaluation; None while it cannot change."""
        return self.owner.regime(options)

    def describe(self):
        return "stage=%s %s" % (self.owner.stage, self.settings.describe())


def _nag_contract(trans, patches):
    """Return (policy, reason) for a Scale-Locked Krea 2 NAG installation."""
    owner = trans.get(NAG_KEY)
    post = patches.get("post_input")
    if owner is None:
        # Any other input patch remains an unknown external modification.
        return None, ("external transformer patches or wrappers are active" if "post_input" in patches else None)
    module = sys.modules.get(type(owner).__module__)
    settings = getattr(owner, "settings", None)
    post_input = getattr(owner, "post_input", None)
    if (module is None or not module.__name__.endswith("krea2_nag")
            or getattr(module, "API_VERSION", None) != 1
            or type(owner) is not getattr(module, "Krea2NAG", None)
            or getattr(owner, "api", None) != 1
            or type(settings) is not getattr(module, "NAGSettings", None)
            or type(post_input) is not getattr(module, "_PostInput", None)
            or post_input.owner is not owner
            or not isinstance(post, list) or len(post) != 1 or post[0] is not post_input
            or getattr(owner, "stage", None) not in ("planner", "highres")
            or not torch.is_tensor(getattr(owner, "negative", None))
            or type(getattr(owner, "negative_tokens", None)) is not int
            or type(getattr(getattr(owner, "stats", None), "active_forwards", None)) is not int
            or settings.identity):
        return None, "unverified Krea 2 NAG patch ownership"
    override = trans.get("optimized_attention_override")
    supported = getattr(module, "attention_override_supported", None)
    if override is not None and not (
            callable(supported) and supported(override)
            or getattr(override, "_sol_krea2_owner", None) is not None):
        return None, "unverified Krea 2 NAG attention override"
    return NAGPolicy(owner, settings, post_input, getattr(owner, "inner", None), owner.negative, override), None


@dataclass(frozen=True)
class QualifiedPatches:
    sol_override: object = None
    diffaid_patch: object = None
    diffaid_wrapper: object = None
    kj_preview_wrapper: object = None
    kj_preview_method: object = None
    kj_preview_code: object = None
    verified_wrappers: tuple = ()
    diffaid_window: DiffAidWindow | None = None
    # Diff-Aid config object admitted with its owner, full window included.
    diffaid_config: object = None
    mode_explorer: ModeExplorerPolicy | None = None
    nag: NAGPolicy | None = None
    spark: SparkPolicy | None = None

    def diffaid_regime(self, options, x):
        """Diff-Aid gain of the NEXT evaluation; None while it cannot change."""
        if self.diffaid_window is None:
            return None
        return self.diffaid_window.regime(options, x)

    def sol_status(self):
        if self.sol_override is None:
            return None
        from sol_h3.krea2 import spectrum_runtime_status
        return spectrum_runtime_status(self.sol_override)

    def phase(self, x, context, refs, model, guided=False):
        """Predict the route of the NEXT real Krea model evaluation.

        ``guided`` is whether that evaluation runs NAG. Unguided evaluations
        (no NAG, or outside its sigma window) attend over one context.
        """
        if self.sol_override is None:
            return "native"
        status = self.sol_status()
        if status is None:
            return None
        settings = status["settings"]
        if status["actual_evaluations"] + 1 <= settings.dense_evaluations:
            return "dense"
        if (refs or status["kernel_unavailable"] or
                getattr(self.sol_override, "_sol_krea2_preprocess", False)):
            return "dense"
        if not self.sparse_kernel_supported(x, model):
            return "dense"
        blocks = getattr(model, "blocks", None)
        if blocks is not None and int(settings.dense_layers) >= len(blocks):
            # Sol keeps its leading layers dense; no layer is sparse-eligible.
            return "dense"
        image = ((x.shape[-2] + model.patch - 1) // model.patch) * (
            (x.shape[-1] + model.patch - 1) // model.patch)
        positive = context.shape[1] + image >= settings.min_tokens
        if self.nag is None or not guided:
            return "sol" if positive else "dense"
        # A guided evaluation runs [negative text | image] as a second Sol
        # attention context; Sol applies its token threshold to each context.
        negative = self.nag.owner.negative_tokens + image >= settings.min_tokens
        return combine_context_routes("sol" if positive else "dense", "sol" if negative else "dense")

    @staticmethod
    def sparse_kernel_supported(x, model):
        """Whether Sol's sparse kernel can serve this device, batch and dtype."""
        # Krea2's native declared DiT compute dtype drives the route;
        # the latent dtype alone does not identify QKV precision.
        if x.device.type != "cuda" or x.shape[0] != 1:
            return False
        dtype = getattr(model, "dtype", None)
        if dtype is torch.float16:
            from sol_h3 import krea2 as sol
            probe = getattr(sol, "fp16_backend_available", None)
            return callable(probe) and bool(probe(x.device))
        return dtype is torch.bfloat16

    def realized_route(self, before, after, model, guided=False, contexts=None):
        return realized_route(self, before, after, model, guided, contexts)


def combine_context_routes(positive, negative):
    """Route name of a guided evaluation from its two context routes."""
    if positive == negative:
        return positive
    return "mixed:positive" if positive == "sol" else "mixed:negative"


def nag_context_counts(policy):
    """NAG's per-context Sol sparse-call counters (CPU integers), or None."""
    nag = getattr(policy, "nag", None)
    stats = getattr(getattr(nag, "owner", None), "stats", None)
    if stats is None:
        return None
    try:
        return (int(stats.sol_positive_sparse), int(stats.sol_negative_sparse), int(stats.sol_unwitnessed))
    except (AttributeError, TypeError, ValueError):
        return None


def realized_route(policy, before, after, model, guided=False, contexts=None):
    """Route a witnessed Sol evaluation actually took (``before``/``after`` statuses).

    An unguided evaluation (no NAG, or outside its window) keeps the
    single-context rule: any sparse call means "sol". A guided evaluation is
    classified per context from NAG's per-context sparse-call deltas
    (``contexts`` = after minus before of ``nag_context_counts``): each
    context must be entirely sparse (one call per eligible block) or entirely
    dense. Anything else, including an aggregate that merely coincides with a
    mixed route, or counters that do not add up, is "partial".
    """
    delta = after["sparse_calls"] - before["sparse_calls"]
    if getattr(policy, "nag", None) is None or not guided:
        return "sol" if delta > 0 else "dense"
    if contexts is None:
        return "partial"
    positive, negative, unwitnessed = contexts
    if unwitnessed or positive + negative != delta:
        return "partial"
    eligible = max(0, len(model.blocks) - int(before["settings"].dense_layers))

    def context_route(calls):
        if calls == 0:
            return "dense"
        return "sol" if calls == eligible else None

    routes = (context_route(positive), context_route(negative))
    if None in routes:
        return "partial"
    return combine_context_routes(*routes)


def _topology(model_options):
    """Bounded structural identifiers only; no tensor values, paths or prompts."""
    trans = model_options.get("transformer_options", {})
    if not isinstance(trans, dict):
        return "transformer_options=invalid"
    patches = trans.get("patches") or {}
    if isinstance(patches, dict):
        patch_names = [str(k)[:64] for k in patches]
    else:
        patch_names = ["<malformed>"]
    replacement = trans.get("patches_replace") or {}
    replace_names = [str(k)[:64] for k in replacement] if isinstance(replacement, dict) else ["<malformed>"]
    wraps = trans.get("wrappers") or {}
    wrappers = []
    if isinstance(wraps, dict):
        for kind, owners in wraps.items():
            if isinstance(owners, dict):
                for key, callbacks in owners.items():
                    if key != SPECTRUM_KEY:
                        wrappers.append(str(kind)[:32] + "." + str(key)[:64] +
                                        ("["+str(len(callbacks))+"]" if isinstance(callbacks, (tuple, list)) else "[malformed]"))
            else:
                wrappers.append(str(kind)[:32] + ".[malformed]")
    else:
        wrappers.append("<malformed>")
    override = trans.get("optimized_attention_override")
    fn = model_options.get("model_function_wrapper")
    owner = type(fn).__name__ if fn is not None else "none"
    return ("patches=" + ",".join(sorted(patch_names)[:12]) +
            "; replace=" + ",".join(sorted(replace_names)[:12]) +
            "; wrappers=" + ",".join(sorted(wrappers)[:16]) +
            "; sol_marker=" + str(SOL_KEY in trans) +
            "; nag_marker=" + str(NAG_KEY in trans) +
            "; sol_owner=" + str(getattr(override, "_sol_krea2_owner", None) is not None) +
            "; model_wrapper=" + owner[:64])


def explain_rejection(model_options, reason):
    """Keep fail-closed behavior and identify exactly which graph topology failed."""
    if reason and "external transformer patches or wrappers are active" in reason:
        return reason + " (" + _topology(model_options) + ")"
    return reason


def qualify(model_options):
    """Return (policy, reason). Does not mutate model options."""
    trans = model_options.get("transformer_options", {}) or {}
    wrappers = _wrappers(trans)
    if wrappers is None:
        return None, "external transformer patches or wrappers are active"
    try:
        entries = list(_entries(wrappers))
    except ValueError:
        return None, "malformed external transformer wrappers"
    if any(not isinstance(kind, str) for kind, _, _ in entries):
        return None, "external transformer patches or wrappers are active"
    if trans.get("patches_replace"):
        return None, "external transformer patches or wrappers are active"

    spark, spark_reason = spark_policy(trans)
    if spark_reason:
        return None, spark_reason
    sol_override = None
    sol_mark = trans.get(SOL_KEY)
    if spark is not None and sol_mark is not None:
        return None, "Spark-Attn and Sol-Krea2 cannot share an attention dispatcher"
    sol_owner = None
    if sol_mark is None and getattr(trans.get("optimized_attention_override"), "_sol_krea2_owner", None) is not None:
        return None, "unverified Sol-Krea2 attention ownership"
    if sol_mark is not None:
        try:
            from sol_h3 import krea2 as sol
        except ImportError:
            return None, "unavailable Sol-Krea2 compatibility contract"
        sol_override = trans.get("optimized_attention_override")
        sol_owner = getattr(sol_override, "_sol_krea2_owner", None)
        status = sol.spectrum_runtime_status(sol_override)
        if (type(sol_mark) is not dict or sol_mark.get("api") != 1 or
                sol_owner is None or status is None or
                status["settings"].tau != sol_mark.get("tau") or
                status["settings"].min_tokens != sol_mark.get("min_tokens") or
                status["settings"].dense_evaluations != sol_mark.get("dense_evaluations") or
                status["settings"].dense_layers != sol_mark.get("dense_layers") or
                (sol_mark.get("extra_tokens") is not None and
                 status["settings"].extra_tokens != sol_mark["extra_tokens"])):
            return None, "unverified Sol-Krea2 attention ownership"

    diffaid_patch, diffaid_wrapper, diffaid_window = None, None, None
    fn_wrapper = model_options.get("model_function_wrapper")
    patches = trans.get("patches", {}) or {}
    if not isinstance(patches, dict) or set(patches) - {"attn1_patch", "attn1_output_patch", "post_input"}:
        return None, "external transformer patches or wrappers are active"
    nag, nag_reason = _nag_contract(trans, patches)
    if nag_reason:
        return None, nag_reason
    mode_explorer = _mode_explorer_contract(entries, patches)
    if nag is not None:
        module = sys.modules.get(type(nag.owner).__module__)
        verify_mode = getattr(module, "_verified_mode_explorer", None)
        mode_present = patches.get("attn1_output_patch") or any(k == MODE_EXPLORER_KEY for _, k, _ in entries)
        if (patches.get("attn1_patch") or fn_wrapper is not None
                or any(k == DIFFAID_WRAPPER for _, k, _ in entries)
                or (mode_present and (mode_explorer is None or not callable(verify_mode)
                                      or not verify_mode(model_options)))):
            return None, "Krea 2 NAG combined with Diff-Aid or unverified ModeExplorer attention modifications is not qualified"
    if (any(k == MODE_EXPLORER_KEY for _, k, _ in entries)
            or "attn1_output_patch" in patches) and mode_explorer is None:
        return None, "unverified ModeExplorer patch or wrapper ownership"
    diffaid_patches = {k: v for k, v in patches.items() if k not in ("attn1_output_patch", "post_input")}
    if mode_explorer is not None and (fn_wrapper is not None or diffaid_patches or
                                      any(k == DIFFAID_WRAPPER for _, k, _ in entries)):
        return None, "ModeExplorer and Diff-Aid combined attention modifications are not qualified"
    if fn_wrapper is not None or diffaid_patches or any(k == DIFFAID_WRAPPER for _, k, _ in entries):
        if (not _registered_type(fn_wrapper, "SharedTimestepWrapper") or
                fn_wrapper.existing_wrapper is not None):
            return None, "unsupported model function wrapper"
        if not isinstance(diffaid_patches, dict) or set(diffaid_patches) - {"attn1_patch"}:
            return None, "external transformer patches or wrappers are active"
        attn = diffaid_patches.get("attn1_patch", [])
        residuals = [v[0] for _, key, v in entries if key == DIFFAID_WRAPPER and len(v) == 1]
        if len(attn) == 1 and not residuals and _registered_type(attn[0], "Krea2AttentionPatch"):
            diffaid_patch = attn[0]
            if diffaid_patch.attention_target not in {"values_only", "keys_and_values"}:
                return None, "unsupported Diff-Aid Krea 2 attention mode"
            owner = diffaid_patch
            config = diffaid_patch.config
            blocks = diffaid_patch.selected_blocks
        elif not attn and len(residuals) == 1 and _registered_type(residuals[0], "Krea2TextResidualWrapper"):
            diffaid_wrapper = residuals[0]
            owner = diffaid_wrapper
            config = diffaid_wrapper.config
            blocks = diffaid_wrapper.selected_blocks
        else:
            return None, "unverified Krea 2 Diff-Aid patch ownership"
        window = _diffaid_window(config)
        if (window is None or not blocks or
                any(type(k) is not int or not 0 <= k < 28 for k in blocks)):
            return None, "invalid Krea 2 Diff-Aid patch configuration"
        # A full window has gain one at every sigma. A partial or ramped window
        # changes the patched operator over the trajectory; the adapter then
        # re-evaluates Diff-Aid's own gain on every call and starts fresh
        # forecast history whenever it changes.
        if not (window[0] <= 0.0 and window[1] >= 1.0):
            diffaid_window = _diffaid_gain_contract(owner, config, window)
            if diffaid_window is None:
                return None, "unverified Krea 2 Diff-Aid sigma-window contract"

    # OUTER_SAMPLE preview observers are outside the solver/denoiser path.
    # Admit the registered KJ observer regardless of its implementation
    # version. All numerical contracts are verified on the actual sampling
    # invocation and every subsequent model evaluation.
    kj_preview = None
    kj_entries = [(kind, values) for kind, key, values in entries if key == KJ_PREVIEW_KEY]
    if kj_entries:
        if (len(kj_entries) != 1 or kj_entries[0][0] != "outer_sample" or
                len(kj_entries[0][1]) != 1 or
                not callable(kj_entries[0][1][0])):
            return None, "invalid KJ PreviewOverride wrapper registration"
        kj_preview = kj_entries[0][1][0]

    allowed = {(kind, key) for kind, key, _ in entries if key == SPECTRUM_KEY}
    if kj_preview is not None:
        allowed.add(("outer_sample", KJ_PREVIEW_KEY))
    if sol_override is not None:
        allowed.update({("outer_sample", SOL_KEY), ("diffusion_model", SOL_KEY)})
    if diffaid_wrapper is not None:
        allowed.add(("diffusion_model", DIFFAID_WRAPPER))
    if mode_explorer is not None:
        allowed.update({("sampler_sample", MODE_EXPLORER_KEY),
                        ("diffusion_model", MODE_EXPLORER_KEY)})
    if any((kind, key) not in allowed or not values for kind, key, values in entries):
        return None, "external transformer patches or wrappers are active"
    if sol_override is not None:
        from sol_h3 import krea2 as sol
        expected = {("outer_sample", SOL_KEY): sol._SamplingScope,
                    ("diffusion_model", SOL_KEY): sol._DiffusionScope}
        for kind, key, values in entries:
            cls = expected.get((kind, key))
            if cls is not None and (
                    len(values) != 1 or type(values[0]) is not cls or
                    values[0].owner is not sol_owner):
                return None, "unverified Sol-Krea2 wrapper ownership"

    frozen = tuple((kind, key, tuple(values)) for kind, key, values in entries if key != SPECTRUM_KEY)
    return QualifiedPatches(
        sol_override, diffaid_patch, diffaid_wrapper, kj_preview,
        type(kj_preview).__call__ if kj_preview is not None else None,
        getattr(type(kj_preview).__call__, "__code__", None) if kj_preview is not None else None,
        frozen, diffaid_window,
        config if (diffaid_patch is not None or diffaid_wrapper is not None) else None,
        mode_explorer, nag, spark,
    ), None


def matches(policy, trans):
    """Verify active invocation retained the audited patch identity."""
    if policy is None:
        if sparse_provider(trans.get("optimized_attention_override")) is not None:
            return False
        wrappers = _wrappers(trans)
        if wrappers is None:
            return False
        try:
            entries = list(_entries(wrappers))
        except ValueError:
            return False
        return not (trans.get("patches") or trans.get("patches_replace") or
                    any(v for kind, key, v in entries if key != SPECTRUM_KEY))
    if policy.spark is not None:
        if not policy.spark.matches(trans):
            return False
    elif sparse_provider(trans.get("optimized_attention_override")) is not None:
        return False
    if trans.get("patches_replace"):
        return False
    patches = trans.get("patches", {}) or {}
    if not isinstance(patches, dict):
        return False
    expected = {}
    if policy.diffaid_patch is not None:
        expected["attn1_patch"] = [policy.diffaid_patch]
    if policy.mode_explorer is not None:
        expected["attn1_output_patch"] = [policy.mode_explorer.hook]
        mode = policy.mode_explorer
        module = sys.modules.get(type(mode.sampler).__module__)
        if (mode.sampler.settings is not mode.settings or module is None
                or mode.diffusion is not getattr(module, "diffusion_wrapper", None)
                or mode.hook is not getattr(module, "attention_feature", None)
                or mode.prepare_native is not getattr(module, "prepare_native_options", None)
                or mode.guidance_pending is not getattr(module, "guidance_pending", None)
                or mode.feature_attempted is not getattr(module, "native_feature_attempted", None)):
            return False
    if policy.nag is not None:
        expected["post_input"] = [policy.nag.post_input]
        if (trans.get(NAG_KEY) is not policy.nag.owner
                or getattr(policy.nag.owner, "settings", None) is not policy.nag.settings
                or getattr(policy.nag.owner, "negative", None) is not policy.nag.negative
                or trans.get("optimized_attention_override") is not policy.nag.attention_override):
            return False
        if policy.mode_explorer is not None:
            module = sys.modules.get(type(policy.nag.owner).__module__)
            verify_mode = getattr(module, "_verified_mode_explorer", None)
            if not callable(verify_mode) or not verify_mode({"transformer_options": trans}):
                return False
    elif trans.get(NAG_KEY) is not None:
        return False
    if patches != expected:
        return False
    if policy.sol_override is not None and trans.get("optimized_attention_override") is not policy.sol_override:
        return False
    diffaid_owner = policy.diffaid_patch if policy.diffaid_patch is not None else policy.diffaid_wrapper
    if diffaid_owner is not None and getattr(diffaid_owner, "config", None) is not policy.diffaid_config:
        # A replaced config (e.g. full window -> partial) was never qualified.
        return False
    if (policy.kj_preview_wrapper is not None and
            (type(policy.kj_preview_wrapper).__call__ is not policy.kj_preview_method or
             getattr(policy.kj_preview_method, "__code__", None) is not policy.kj_preview_code)):
        return False
    try:
        wrapper_items = list(_entries(_wrappers(trans) or {}))
    except ValueError:
        return False
    current_wrappers = tuple((kind, key, tuple(values)) for kind, key, values in wrapper_items if key != SPECTRUM_KEY)
    if len(current_wrappers) != len(policy.verified_wrappers):
        return False
    for current, admitted in zip(current_wrappers, policy.verified_wrappers):
        if (current[:2] != admitted[:2] or len(current[2]) != len(admitted[2]) or
                any(a is not b for a, b in zip(current[2], admitted[2]))):
            return False
    allowed = {(kind, key) for kind, key, _ in wrapper_items if key == SPECTRUM_KEY}
    if policy.sol_override is not None:
        allowed.update({("outer_sample", SOL_KEY), ("diffusion_model", SOL_KEY)})
    if policy.kj_preview_wrapper is not None:
        allowed.add(("outer_sample", KJ_PREVIEW_KEY))
    if policy.diffaid_wrapper is not None:
        allowed.add(("diffusion_model", DIFFAID_WRAPPER))
    if policy.mode_explorer is not None:
        allowed.update({("sampler_sample", MODE_EXPLORER_KEY),
                        ("diffusion_model", MODE_EXPLORER_KEY)})
    for kind, key, wrappers in wrapper_items:
        if (kind, key) not in allowed:
            return False
        if key == KJ_PREVIEW_KEY and (
                kind != "outer_sample" or len(wrappers) != 1 or
                wrappers[0] is not policy.kj_preview_wrapper):
            return False
        if key == DIFFAID_WRAPPER and (
                len(wrappers) != 1 or wrappers[0] is not policy.diffaid_wrapper):
            return False
    return True
