"""Verified generic Spark-Attn dispatch for native Krea 2.

Krea 2 materializes Q/K/V and never enters the stateful chunked producer.
The generic Spark override only accumulates log-once keys; its output does
not depend on previous evaluations. Do not qualify VSA, SLA, or Sol modes
through this contract, or arbitrary wrapped attention implementations.
"""
import sys
import math
from dataclasses import dataclass
from types import FunctionType


def _closure(fn, factory, names):
    if (not isinstance(fn, FunctionType) or not isinstance(factory, FunctionType)
            or fn.__globals__ is not factory.__globals__
            or not any(code is fn.__code__ for code in factory.__code__.co_consts)
            or fn.__code__.co_freevars != names):
        return None
    try:
        return tuple(cell.cell_contents for cell in fn.__closure__)
    except (TypeError, ValueError):
        return None


def sparse_provider(override):
    """Recognize the actual loaded core or standalone sparse node module."""
    module = sys.modules.get(getattr(override, "__module__", None))
    if module is None:
        return None
    if ((module.__name__.replace("\\", "/").rsplit("/", 1)[-1] in ("nodes_sparse_attention", "comfy_extras.nodes_sparse_attention")
             and getattr(module, "BlockSparseAttention", None) is not None)
            or (module.__name__.endswith(".nodes")
                and getattr(module, "SparkAttnPatch", None) is not None
                and getattr(module, "SparkAttnExtension", None) is not None)):
        return module
    return None


def spark_owner(override, dense_supported):
    module = sparse_provider(override)
    if module is None or getattr(override, "__globals__", None) is not vars(module):
        return None
    cells = _closure(override, getattr(module, "make_attention_override", None), ("patch", "previous"))
    if cells is None:
        return None
    patch, previous = cells
    if (type(patch) is not getattr(module, "SparseAttnPatch", None)
            or getattr(patch, "spark_attn", None) is not True
            or getattr(patch, "vsa", None) is not False
            or getattr(patch, "extra_tokens", None) != 0
            or type(getattr(patch, "installed", None)) is not set
            or override not in patch.installed
            or (previous is not None and not dense_supported(previous))):
        return None
    return patch


def spark_options_owner(trans, dense_supported):
    override = trans.get("optimized_attention_override")
    owner = spark_owner(override, dense_supported)
    if owner is None:
        return None
    chunked = trans.get("chunked_attention_override")
    if chunked is not None:
        module = sparse_provider(override)
        cells = _closure(chunked, getattr(module, "make_chunked_override", None), ("patch",))
        if cells is None or cells[0] is not owner:
            return None
    return owner


def _callbacks(model_patcher):
    callbacks = getattr(model_patcher, "callbacks", {}) or {}
    prepare = (callbacks.get("on_prepare_state", {}) or {}).get("block_sparse_attention", ())
    cleanup = (callbacks.get("on_cleanup", {}) or {}).get("block_sparse_attention", ())
    return prepare, cleanup


def _callbacks_belong_to(prepare, cleanup, module, owner):
    if len(prepare) != 1 or len(cleanup) != 1:
        return False
    factory = getattr(module, "apply_block_sparse_attention", None)
    if not isinstance(factory, FunctionType):
        return False
    # Distinguish the two lambdas by their positional arity as well as ownership.
    for fn, arity in ((prepare[0], 3), (cleanup[0], 1)):
        cells = _closure(fn, factory, ("patch",))
        if cells is None or cells[0] is not owner or fn.__code__.co_argcount != arity:
            return False
    return True


def spark_callbacks_match(model_patcher, trans, dense_supported):
    """Check that the per-evaluation reinstaller belongs to the admitted override."""
    prepare, cleanup = _callbacks(model_patcher)
    owner = spark_options_owner(trans, dense_supported)
    if owner is None:
        return not prepare and not cleanup
    module = sparse_provider(trans["optimized_attention_override"])
    return _callbacks_belong_to(prepare, cleanup, module, owner)


def restored_spark_override(model_patcher, trans, dense_supported):
    """Return a verified reinstaller over a later dense selector, or None.

    Reuse a provider-owned closure for the same fallback when possible. The
    provider shares its installed set across model clones; never mutate the
    caller's transformer options here.
    """
    current = trans.get("optimized_attention_override")
    chunked = trans.get("chunked_attention_override")
    if current is None or not dense_supported(current) or chunked is None:
        return None
    module = sparse_provider(chunked)
    if module is None:
        return None
    cells = _closure(chunked, getattr(module, "make_chunked_override", None), ("patch",))
    if cells is None:
        return None
    owner, = cells
    if (type(owner) is not getattr(module, "SparseAttnPatch", None)
            or owner.spark_attn is not True or owner.vsa is not False or owner.extra_tokens != 0
            or type(getattr(owner, "installed", None)) is not set
            or not _callbacks_belong_to(*_callbacks(model_patcher), module, owner)):
        return None
    for override in tuple(owner.installed):
        cells = _closure(override, module.make_attention_override, ("patch", "previous"))
        if cells is not None and cells[0] is owner and cells[1] is current:
            return override
    private = dict(trans)
    module.install_override(owner, private)
    if not spark_callbacks_match(model_patcher, private, dense_supported):
        raise RuntimeError("Could not restore the verified Spark-Attn dispatcher over the dense selector.")
    return private["optimized_attention_override"]


def rebind_after_dense_selector(model, dense_supported):
    """Promote one verified Spark reinstaller over a later dense selector on a clone."""
    trans = model.model_options.get("transformer_options", {})
    override = restored_spark_override(model, trans, dense_supported)
    if override is None:
        return model
    clone = model.clone()
    clone.model_options["transformer_options"]["optimized_attention_override"] = override
    return clone


def rebind_sampling_options(model_patcher, model_options, dense_supported):
    """Normalize the private CFGGuider sampling options before qualification."""
    if model_patcher is None:
        return
    trans = model_options.get("transformer_options", {})
    override = restored_spark_override(model_patcher, trans, dense_supported)
    if override is not None:
        trans["optimized_attention_override"] = override


def is_kj_loader_sage(override):
    """Recognize KJ diffusion loader and Sage patch node dispatchers."""
    if not isinstance(override, FunctionType):
        return False
    module = sys.modules.get(override.__module__)
    if (module is None or not module.__name__.endswith(".nodes.model_optimization_nodes")
            or override.__globals__ is not vars(module)):
        return False
    loads = (getattr(getattr(module, "DiffusionModelLoaderKJ", None), "patch_and_load", None),
             getattr(getattr(module, "PathchSageAttentionKJ", None), "patch", None))
    factory = getattr(module, "get_sage_func", None)
    if (not isinstance(factory, FunctionType)
            or not any(isinstance(load, FunctionType)
                       and any(code is override.__code__ for code in load.__code__.co_consts)
                       for load in loads)
            or override.__name__ != "attention_override_sage"
            or override.__code__.co_freevars != ("new_attention",)):
        return False
    try:
        attention = getattr(override.__closure__[0].cell_contents, "__wrapped__", None)
    except ValueError:  # empty closure cell
        return False
    return (isinstance(attention, FunctionType) and attention.__globals__ is vars(module)
            and any(code is attention.__code__ for code in factory.__code__.co_consts))


def is_core_attention_backend(override):
    """Recognize the built-in selector's dense PyTorch or Kitchen override."""
    if not isinstance(override, FunctionType):
        return False

    from comfy.ldm.modules import attention
    from comfy.model_patcher import ModelPatcher

    setter = getattr(ModelPatcher, "set_model_optimized_attention", None)
    if (not isinstance(setter, FunctionType) or override.__globals__ is not setter.__globals__
            or not any(code is override.__code__ for code in setter.__code__.co_consts)
            or override.__code__.co_freevars != ("optimized_attention",)):
        return False
    try:
        backend = override.__closure__[0].cell_contents
    except ValueError:  # empty closure cell
        return False
    if backend is not attention.attention_pytorch:
        kitchen = getattr(attention, "attention_comfy_kitchen_int8", None)
        if kitchen is None or backend is not kitchen:
            return False
    return getattr(override, "container_function", None) is getattr(backend, "container_function", None)


def _dense_override(override):
    return is_core_attention_backend(override) or is_kj_loader_sage(override)



def spark_signature(owner):
    """Snapshot all generic-dispatch settings, excluding log/cache state."""
    try:
        values = (float(owner.sigma_start), float(owner.sigma_end),
                  float(owner.tau), float(owner.topk_ratio))
        if not all(math.isfinite(v) for v in values) or values[0] < values[1]:
            return None
        return (*values, owner.min_tokens, frozenset(owner.dense_blocks),
                owner.sink_conditioning, owner.extra_tokens, owner.vsa, owner.spark_attn,
                getattr(owner, "keep_ratio_short", None),
                getattr(owner, "short_seconds", None), getattr(owner, "long_seconds", None))
    except (AttributeError, TypeError, ValueError):
        return None


@dataclass(frozen=True)
class SparkPolicy:
    override: object
    owner: object
    signature: tuple
    chunked: object

    def matches(self, trans):
        return (trans.get("optimized_attention_override") is self.override
                and trans.get("chunked_attention_override") is self.chunked
                and trans.get("minimax_h3_layout") is None
                and spark_options_owner(trans, _dense_override) is self.owner
                and spark_signature(self.owner) == self.signature)

    def phase(self, options):
        # The generic provider uses the first sigma, inclusive endpoints,
        # and regards an absent sigma as inside its window. The label is an
        # operator regime, not evidence that a CUDA sparse kernel executed.
        sigmas = options.get("sigmas")
        if sigmas is None:
            return "spark-window"
        try:
            sigma = float(sigmas[0])
        except (IndexError, TypeError, ValueError, RuntimeError):
            return None
        if not math.isfinite(sigma):
            return None
        start, end = self.signature[:2]
        return "spark-window" if end <= sigma <= start else "spark-outside-window"


def spark_policy(trans):
    override = trans.get("optimized_attention_override")
    if sparse_provider(override) is None:
        return None, None
    owner = spark_options_owner(trans, _dense_override)
    signature = spark_signature(owner) if owner is not None else None
    if signature is None or trans.get("minimax_h3_layout") is not None:
        return None, "unqualified block-sparse attention dispatcher"
    return SparkPolicy(override, owner, signature, trans.get("chunked_attention_override")), None
