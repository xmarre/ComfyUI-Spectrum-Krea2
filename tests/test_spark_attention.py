"""Spark ownership regression tests, independent of CUDA and optional custom nodes."""
import sys
from types import ModuleType

import pytest

from comfyui_spectrum_krea2.spark_attention import spark_owner, spark_options_owner, spark_callbacks_match


@pytest.fixture
def provider(monkeypatch):
    module = ModuleType("test_spark.nodes")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec("""
class SparkAttnPatch: pass
class SparkAttnExtension: pass
class SparseAttnPatch:
    def __init__(self):
        self.spark_attn = True
        self.vsa = False
        self.extra_tokens = 0
        self.installed = set()
    def reset(self): pass
def make_attention_override(patch, previous):
    def override(func, *args, **kwargs):
        assert patch.spark_attn
        return (previous or func)(*args, **kwargs)
    return override
def make_chunked_override(patch):
    def override(*args):
        return patch
    return override
def install_override(patch, options):
    current = options.get("optimized_attention_override")
    if current not in patch.installed:
        fn = make_attention_override(patch, current)
        patch.installed.add(fn)
        options["optimized_attention_override"] = fn
def apply_block_sparse_attention(patch, options):
    install_override(patch, options)
    return (lambda model_patcher, timestep, model_options: install_override(patch, model_options),
            lambda model_patcher: patch.reset())
""", vars(module))
    return module


def test_spark_installed_owner_and_dense_fallback(provider):
    patch = provider.SparseAttnPatch()
    dense = lambda *a: None
    supported = lambda fn: fn is dense
    trans = {"optimized_attention_override": dense}
    prepare, cleanup = provider.apply_block_sparse_attention(patch, trans)
    trans["chunked_attention_override"] = provider.make_chunked_override(patch)
    override = trans["optimized_attention_override"]
    assert spark_owner(override, supported) is patch
    assert spark_options_owner(trans, supported) is patch
    assert spark_owner(override, lambda fn: False) is None
    class Patcher:
        callbacks = {"on_prepare_state": {"block_sparse_attention": [prepare]},
                     "on_cleanup": {"block_sparse_attention": [cleanup]}}
    assert spark_callbacks_match(Patcher(), trans, supported)
    prepare(None, None, trans)
    assert trans["optimized_attention_override"] is override
    trans["chunked_attention_override"] = provider.make_chunked_override(provider.SparseAttnPatch())
    assert spark_options_owner(trans, supported) is None
    assert not spark_callbacks_match(Patcher(), trans, supported)


def test_other_modes_uninstalled_and_nested_override_fail_closed(provider):
    patch = provider.SparseAttnPatch()
    supported = lambda fn: False
    uninstalled = provider.make_attention_override(patch, None)
    assert spark_owner(uninstalled, supported) is None
    trans = {}
    provider.install_override(patch, trans)
    override = trans["optimized_attention_override"]
    assert spark_owner(override, supported) is patch
    patch.spark_attn = False
    assert spark_owner(override, supported) is None
    patch.spark_attn = True
    second = provider.SparseAttnPatch()
    provider.install_override(second, trans)
    assert spark_owner(trans["optimized_attention_override"], supported) is None


def test_forecast_spark_window_and_identity(provider):
    from comfyui_spectrum_krea2.qualified_patches import qualify, matches
    from comfyui_spectrum_krea2.adapter import predicted_phase
    patch = provider.SparseAttnPatch()
    patch.sigma_start, patch.sigma_end = 0.8, 0.2
    patch.tau, patch.topk_ratio = 1.3, 0.2
    patch.min_tokens, patch.dense_blocks, patch.sink_conditioning = 0, {0}, "off"
    trans = {}
    provider.install_override(patch, trans)
    trans["chunked_attention_override"] = provider.make_chunked_override(patch)
    policy, reason = qualify({"transformer_options": trans})
    assert reason is None and policy.spark.owner is patch
    assert matches(policy, trans)
    for sigma, expected in [(1.0, "spark-outside-window"), (0.8, "spark-window"),
                            (0.5, "spark-window"), (0.2, "spark-window"),
                            (0.1, "spark-outside-window")]:
        assert predicted_phase(policy, None, None, None, None, False, {"sigmas": [sigma]}) == expected
    assert policy.spark.phase({}) == "spark-window"
    assert policy.spark.phase({"sigmas": []}) is None
    assert not matches(policy, {**trans, "optimized_attention_override": None})
    assert not matches(policy, {**trans, "chunked_attention_override": None})
    patch.dense_blocks.add(1)
    assert not matches(policy, trans)
    patch.dense_blocks.remove(1)
    assert matches(policy, trans)
    patch.spark_attn = False
    assert qualify({"transformer_options": trans})[0] is None


def test_partition_phase_requires_a_matching_native_witness():
    from types import SimpleNamespace
    import torch

    from comfyui_spectrum_krea2.adapter import (
        predicted_phase, spark_partition_matches, spark_partition_witness,
    )

    class Owner:
        state = (4, ("dense", "dense", "dense"), 0, 0, ("dense", "dense", "dense"))

        def spark_partition_phase(self, options, image_tokens, device, dtype):
            assert image_tokens == 12
            assert dtype is torch.float32 and device.type == "cpu"
            route = "spark" if options["eligible"] else "dense"
            return ("native", route, route)

        def spark_partition_witness(self):
            return self.state

    owner = Owner()
    policy = SimpleNamespace(nag=SimpleNamespace(owner=owner),
                             spark=SimpleNamespace(phase=lambda _: "spark-window"))
    latent = torch.empty(1, 16, 5, 7)
    context = torch.empty(1, 4, 8)
    model = SimpleNamespace(patch=2)
    phase = predicted_phase(policy, latent, context, None, model, True, {"eligible": True})
    dense = predicted_phase(policy, latent, context, None, model, True, {"eligible": False})
    assert phase != dense
    assert predicted_phase(policy, latent, context, None, model, False) == "spark-window"
    before = spark_partition_witness(policy, phase)
    assert not spark_partition_matches(policy, phase, before)
    owner.state = (5, phase[2], 2, 2, phase[2])
    assert spark_partition_matches(policy, phase, before)
    owner.state = (5, phase[2], 2, 1, ("native", "spark", "dense"))
    assert not spark_partition_matches(policy, phase, before)
    # Equal counts cannot hide a missing, duplicated, or rerouted block.
    owner.state = (5, phase[2], 2, 2, ("spark", "native", "spark"))
    assert not spark_partition_matches(policy, phase, before)
    owner.state = (5, phase[2], 2, 2, ("native", "duplicate", "spark"))
    assert not spark_partition_matches(policy, phase, before)
    owner.state = (5, dense[2], 0, 0, dense[2])
    assert not spark_partition_matches(policy, phase, before)
