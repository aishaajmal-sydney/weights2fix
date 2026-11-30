"""Edits a Weights2Fix agent can make, and their exact replay.

An edit is either a string (Python run in the sandbox, which may change weights but never runs the network), or a
dict {"op": "prune", "module": name, "channels": [...]} that removes output channels of one convolution together with
everything that depends on them (the next layers' input channels, normalisation channels, ...). Structural pruning
is done here, by our code, with torch_pruning's dependency graph; the agent only decides WHAT to remove. Tracing the
graph needs one forward pass on a random input, which gives the agent no information about accuracy.
"""
from __future__ import annotations

from . import sandbox


def replay(model, edit, size: int = 448) -> dict:
    if isinstance(edit, str):
        return sandbox.run(edit, model)
    if isinstance(edit, dict) and edit.get("op") == "prune":
        return apply_prune(model, edit["module"], edit["channels"], size)
    if isinstance(edit, dict) and edit.get("op") == "load_buffers":
        return load_buffers(model, edit["file"])
    return {"ok": False, "output": "", "error": f"unknown edit {str(edit)[:200]}"}


def save_buffers(model, path: str, names) -> None:
    """Save the normalisation statistics of the named modules (running_mean, running_var, num_batches_tracked), so that
    an edit computed from images (recalibrate_normalisation) replays exactly without the images."""
    import torch
    mods = dict(model.named_modules())
    state = {}
    for n in names:
        for b in ("running_mean", "running_var", "num_batches_tracked"):
            t = getattr(mods[n], b, None)
            if t is not None:
                state[f"{n}.{b}"] = t.detach().cpu().clone()
    torch.save(state, path)


def load_buffers(model, path: str) -> dict:
    import torch
    try:
        state = torch.load(path, map_location="cpu")
        mods = dict(model.named_modules())
        with torch.no_grad():
            for key, v in state.items():
                n, b = key.rsplit(".", 1)
                t = getattr(mods[n], b, None)
                if t is None or t.shape != v.shape:
                    return {"ok": False, "output": "", "error": f"cannot load {key}: buffer missing or shape changed"}
                t.copy_(v.to(t.dtype))
        return {"ok": True, "output": f"loaded {len(state)} normalisation buffers", "error": ""}
    except Exception as e:
        return {"ok": False, "output": "", "error": f"{type(e).__name__}: {e}"}


def apply_prune(model, module: str, channels, size: int = 448) -> dict:
    try:
        import torch
        import torch_pruning as tp
    except ImportError:
        return {"ok": False, "output": "", "error": "torch_pruning not installed (pip install torch-pruning)"}
    mods = dict(model.named_modules())
    if module not in mods:
        return {"ok": False, "output": "", "error": f"no module named '{module}'"}
    m = mods[module]
    if not isinstance(m, torch.nn.Conv2d) or isinstance(m, torch.nn.ConvTranspose2d):
        return {"ok": False, "output": "", "error": f"'{module}' is {type(m).__name__}; prune_channels takes a Conv2d"}
    if getattr(model, "_patched_head", None) == module:
        return {"ok": False, "output": "", "error": f"'{module}' is the output layer: its channels are the classes "
                "and cannot be removed"}
    n_out = m.out_channels
    idx = sorted({int(c) for c in channels})
    if not idx or idx[0] < 0 or idx[-1] >= n_out:
        return {"ok": False, "output": "", "error": f"channels must be in 0..{n_out - 1}"}
    if len(idx) >= n_out:
        return {"ok": False, "output": "", "error": "cannot remove every channel of a layer"}
    try:
        model.eval()
        with torch.enable_grad():          # torch_pruning traces layer connections through autograd (no training)
            dg = tp.DependencyGraph().build_dependency(model, example_inputs=torch.randn(1, 3, 64, 64))
        group = dg.get_pruning_group(m, tp.prune_conv_out_channels, idxs=idx)
        if not dg.check_pruning_group(group):
            return {"ok": False, "output": "", "error": "this removal would break the network (e.g. a layer's "
                    "channels must stay divisible by its GroupNorm groups, or depthwise / residual constraints)"}
        for dep, gidx in group:                    # GroupNorm: channels left must stay a multiple of num_groups
            tm = getattr(dep.target, "module", None)
            if isinstance(tm, torch.nn.GroupNorm):
                left = tm.num_channels - len(gidx)
                if left < tm.num_groups or left % tm.num_groups:
                    return {"ok": False, "output": "", "error": (
                        f"this removal would leave {left} channels in a GroupNorm with {tm.num_groups} groups "
                        f"({dep.target.name.split(' ')[0]}); remove a number of channels that keeps it a multiple of "
                        f"{tm.num_groups}")}
        touched = sorted({dep.target.name.split(" ")[0] for dep, _ in group})
        with torch.no_grad():
            group.prune()
            model(torch.randn(1, 3, 64, 64))                      # structural sanity check (not a score)
    except Exception as e:
        return {"ok": False, "output": "", "error": f"pruning failed: {type(e).__name__}: {str(e)[:300]}"}
    return {"ok": True, "output": f"removed {len(idx)} of {n_out} output channels of {module}; layers adjusted: "
                                  f"{', '.join(touched[:12])}{' ...' if len(touched) > 12 else ''}", "error": None}
