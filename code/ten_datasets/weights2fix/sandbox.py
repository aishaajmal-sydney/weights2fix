"""Run agent-written weight-editing code with NO gradient training and no access outside the model.

The code receives `model` (the current network, eval mode), `torch`, `nn`, `F`, `math`, `np`
(and `tp` = torch_pruning when allowed). It runs under torch.no_grad(); a static check refuses
gradients, optimisers, training mode, file/network/system access and dunder tricks.
"""
from __future__ import annotations

import ast
import contextlib
import io
import math
import signal

BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "importlib", "os", "sys", "subprocess", "socket",
                "pickle", "shutil", "pathlib", "requests", "urllib", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint"}
BANNED_ATTRS = {"backward", "grad", "autograd", "optim", "requires_grad_", "zero_grad", "register_hook",
                "register_full_backward_hook", "register_backward_hook", "set_grad_enabled", "enable_grad", "train",
                "load", "save", "load_state_dict", "hub", "cuda", "os", "sys", "subprocess", "serialization",
                "tofile", "fromfile", "savetxt", "loadtxt", "savez", "savez_compressed", "genfromtxt", "open_memmap"}
BANNED = BANNED_NAMES | BANNED_ATTRS          # kept for reference
ALLOWED_IMPORTS = {"torch", "torch.nn", "torch.nn.functional", "math", "numpy"}
# running the network by other routes (direct .forward, hook removal, re-implementing layers functionally)
FORWARD_ATTRS = {"forward", "_call_impl", "_wrapped_call_impl", "_forward_pre_hooks", "_forward_hooks",
                 "_forward_hooks_with_kwargs", "_forward_pre_hooks_with_kwargs", "conv1d", "conv2d", "conv3d",
                 "conv_transpose2d", "linear", "bilinear", "group_norm", "batch_norm", "layer_norm", "instance_norm",
                 "interpolate", "upsample", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d", "pixel_shuffle",
                 "scaled_dot_product_attention", "multi_head_attention_forward", "functional_call", "func"}


def check(code: str, allow_pruning_lib: bool = False, allow_forward: bool | None = None) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    errs, allowed = [], ALLOWED_IMPORTS | ({"torch_pruning"} if allow_pruning_lib else set())
    if allow_forward is None:
        allow_forward = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            errs += [f"import '{a.name}' not allowed" for a in node.names if a.name not in allowed]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "") not in allowed:
                errs.append(f"import from '{node.module}' not allowed")
        elif isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            errs.append(f"name '{node.id}' not allowed")
        elif isinstance(node, ast.Attribute) and (node.attr in BANNED_ATTRS or node.attr.startswith("__")):
            errs.append(f"attribute '.{node.attr}' not allowed (no gradients, training, files or system access)")
        elif isinstance(node, ast.Attribute) and not allow_forward and node.attr in FORWARD_ATTRS:
            errs.append(f"'.{node.attr}' not allowed: do not run or re-implement the network on inputs in run_edit "
                        f"(use evaluate / activation_stats / view_predictions)")
    for node in ast.walk(tree):                      # no state kept on library modules between edits
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else [])
        for t in targets:
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id in (
                    "torch", "nn", "F", "np", "math", "tp"):
                errs.append(f"do not store values on '{t.value.id}' (nothing is kept between run_edit calls; "
                            f"recompute what you need inside each edit)")
    return sorted(set(errs))


class _Timeout(Exception):
    pass


class ForwardBlocked(Exception):
    pass


def _block_forward(model):
    """Forward pre-hooks on every module: any call of the network or one of its layers raises ForwardBlocked."""
    def hook(mod, inp):
        raise ForwardBlocked("running the network or any of its layers on an input is not allowed in run_edit; "
                             "use the evaluate / activation_stats / view_predictions tools (they cost evaluations)")
    return [m.register_forward_pre_hook(hook) for m in model.modules()]


def run(code: str, model, allow_pruning_lib: bool = False, timeout_s: int = 180, max_out: int = 6000,
        allow_forward: bool | None = None) -> dict:
    """Execute code against model in place. Returns {ok, output, error}.

    allow_forward (default False, for every task): any call of the network or its layers raises, as in Takehi et al.:
    the network is only run through the budgeted tools. Structural pruning is a separate tool (edits.apply_prune)."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    if allow_forward is None:
        allow_forward = False
    errs = check(code, allow_pruning_lib, allow_forward)
    if errs:
        return {"ok": False, "output": "", "error": "REFUSED: " + "; ".join(errs)}
    env = {"model": model, "torch": torch, "nn": nn, "F": F, "math": math, "np": np}
    if allow_pruning_lib:
        try:
            import torch_pruning as tp
            env["tp"] = tp
        except ImportError:
            pass
    buf = io.StringIO()

    def on_alarm(*_):
        raise _Timeout()
    hooks = [] if allow_forward else _block_forward(model)
    old = signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(timeout_s)
    try:
        with contextlib.redirect_stdout(buf), torch.no_grad():
            exec(compile(code, "<edit>", "exec"), env)  # noqa: S102 - checked above; model-only namespace
        ok, err = True, None
    except _Timeout:
        ok, err = False, f"timed out after {timeout_s} s"
    except ForwardBlocked as e:
        ok, err = False, f"REFUSED: {e}"
    except Exception as e:
        ok, err = False, f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        for h in hooks:
            h.remove()
    out = buf.getvalue()
    if len(out) > max_out:
        out = out[:max_out] + f"\n[output truncated at {max_out} characters]"
    model.eval()
    return {"ok": ok, "output": out, "error": err}
