# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 xmarre
"""Source contracts for the audited native execution paths, not version strings."""
import ast
import hashlib
import inspect
import json
import textwrap
from functools import lru_cache
from .contracts import CONTRACTS
from .variants import GATED_PROJECTIONS, PREFETCH, PROJECTIONS, RELEASES

_VARIANTS = {
    "prefetch": PREFETCH, "projections": PROJECTIONS, "gated_projections": GATED_PROJECTIONS,
}


def canonical_ast(node):
    # ast.dump formatting and optional empty fields differ across Python minors.
    # Retain every nonempty semantic field in an explicitly serialized schema.
    if isinstance(node, ast.AST):
        fields = {name: canonical_ast(value) for name, value in ast.iter_fields(node)
                  if value is not None and value != []}
        return {"node": type(node).__name__, "fields": fields}
    if isinstance(node, list):
        return [canonical_ast(value) for value in node]
    if node is Ellipsis:
        return {"literal": "ellipsis"}
    if isinstance(node, bytes):
        return {"literal": "bytes", "hex": node.hex()}
    if isinstance(node, complex):
        return {"literal": "complex", "real": node.real, "imag": node.imag}
    return node


def source_digest(source):
    normalized = canonical_ast(ast.parse(textwrap.dedent(source)))
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def digest(function):
    return source_digest(inspect.getsource(function))


@lru_cache(maxsize=64)
def verified(function, contract, variant=None):
    try:
        actual = digest(function)
        if variant is not None:
            return actual == _VARIANTS[variant][contract]
        return actual == CONTRACTS[contract] or actual == RELEASES.get(contract)
    except (OSError, TypeError, KeyError, SyntaxError):
        return False


def native_model(inner):
    return (type(inner).__module__ == "comfy.ldm.krea2.model" and
            type(inner).__name__ == "SingleStreamDiT" and
            all(hasattr(inner, x) for x in ("last", "tmlp", "blocks", "patch", "channels", "tdim")))


def model_contract(inner):
    if not native_model(inner):
        return False
    if any(k in inner.__dict__ for k in ("forward", "_forward", "_forward_native", "process_img", "_unpack_context")):
        return False
    methods = {"model._forward": type(inner)._forward, "model.forward": type(inner).forward,
               "model.process_img": type(inner).process_img,
               "model._unpack_context": type(inner)._unpack_context,
               "last.forward": type(inner.last).forward}
    if "forward" in inner.last.__dict__:
        return False
    # Match the wrapper and block loop as a pair. The capture hook clones
    # final-layer inputs, so reuse of the joint buffer cannot mutate history.
    prefetch = verified(type(inner).forward, "model.forward", "prefetch")
    if prefetch and not hasattr(inner, "diffusion_graphs"):
        return False

    source = inspect.getmodule(type(inner))
    grouped = hasattr(source, "_project_group")
    gated = hasattr(source, "_prepare_gate")
    if gated:
        if not (prefetch and grouped):
            return False
        methods["model._forward_native"] = getattr(type(inner), "_forward_native", None)

    projection_variant = "gated_projections" if gated else "projections"
    projection_contract = _VARIANTS[projection_variant]

    def matches(fn, key):
        if gated and key in GATED_PROJECTIONS:
            return verified(fn, key, "gated_projections")
        variant = "prefetch" if prefetch and key in PREFETCH else None
        return verified(fn, key, variant)

    if not all(matches(fn, key) for key, fn in methods.items()):
        return False
    if grouped and not all(verified(getattr(source, key.removeprefix("native."), None), key,
                                    projection_variant)
                           for key in projection_contract if key.startswith("native.")):
        return False
    for module in inner.modules():
        if "forward" in module.__dict__ or module._forward_hooks or module._forward_pre_hooks:
            return False
        if type(module).__module__ == "comfy.ldm.krea2.model":
            key = type(module).__name__ + ".forward"
            if grouped and key in projection_contract:
                if not verified(type(module).forward, key, projection_variant):
                    return False
            elif not matches(type(module).forward, key):
                return False
        elif grouped and hasattr(type(module), "shared_int8_input"):
            use_shared = getattr(source, "_SHARE_INT8", False)
            if (gated or use_shared) and not all(
                name not in module.__dict__ and verified(getattr(type(module), name, None), key, projection_variant)
                for key in projection_contract if key.startswith("linear.")
                for name in (key.removeprefix("linear."),)
            ):
                return False
    return True
