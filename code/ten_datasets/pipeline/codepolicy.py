"""What agent-written model code may use (agents.custom_model_policy in the config).

  "own_architecture"       (default, supervisor's rule): the architecture must be built by the agent from
                           basic PyTorch layers. Ready-made architecture libraries (segmentation_models_pytorch,
                           timm, torchvision.models, ...) and hub downloads are not allowed. Trained from scratch.
  "pretrained_backbones"   like above, but a pretrained timm/torchvision backbone may be used as a feature
                           extractor (segmentation_models_pytorch is still not allowed).
  "any"                    no restriction (any library).

The check is a static scan of the code (imports and a few dynamic-import escape hatches). It is enforced when
the agent writes a model, when it checks it, and again before every training run.
"""
from __future__ import annotations

import ast

ALLOWED_BASE = {"torch", "math", "functools", "itertools", "collections", "typing", "dataclasses",
                "numbers", "operator", "__future__", "copy", "enum", "warnings"}
BACKBONE_LIBS = {"timm", "torchvision"}
ALWAYS_BANNED_NAMES = {"__import__", "importlib", "exec", "eval", "compile", "open", "subprocess", "os", "sys",
                       "socket", "urllib", "requests", "shutil", "pathlib"}
BANNED_ATTR_CHAINS = {("torch", "hub")}

POLICY_TEXT = {
    "own_architecture": (
        "MODEL CODE RULE: design your OWN architecture from basic PyTorch building blocks (torch, torch.nn, "
        "torch.nn.functional: convolutions, normalisation, activations, pooling, attention you write yourself, "
        "etc.). Do NOT use ready-made architectures or architecture libraries: no segmentation_models_pytorch, "
        "no timm, no torchvision.models, no torch.hub. No pretrained weights are available; models train from "
        "scratch. You may import only: torch (and its submodules except torch.hub), math, functools, itertools, "
        "collections, typing, dataclasses, copy, enum, warnings."),
    "pretrained_backbones": (
        "MODEL CODE RULE: design your OWN architecture. You may use a pretrained timm or torchvision backbone "
        "only as a feature extractor (cached weights only); the rest (decoder, fusion, heads, new blocks) must "
        "be your own PyTorch code. segmentation_models_pytorch and torch.hub are not allowed."),
    "any": "MODEL CODE RULE: you may import torch, torchvision, timm and segmentation_models_pytorch.",
}


def policy_text(policy: str) -> str:
    return POLICY_TEXT.get(policy, POLICY_TEXT["any"])


def _attr_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return tuple(reversed(parts))


def check_code(code: str, policy: str) -> list[str]:
    """Return a list of violations (empty = allowed)."""
    if policy == "any":
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    allowed = set(ALLOWED_BASE) | (BACKBONE_LIBS if policy == "pretrained_backbones" else set())
    errs = []
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                errs.append("relative imports are not allowed")
            mods = [node.module or ""]
        for m in mods:
            root = m.split(".")[0]
            if root not in allowed:
                errs.append(f"import of '{m}' is not allowed")
            if m.startswith("torch.hub") or (policy == "own_architecture" and m.startswith("torchvision")):
                errs.append(f"import of '{m}' is not allowed")
            if isinstance(node, ast.ImportFrom) and m == "torch":
                for a in node.names:
                    if a.name == "hub":
                        errs.append("torch.hub is not allowed")
        if isinstance(node, ast.Name) and node.id in ALWAYS_BANNED_NAMES:
            errs.append(f"use of '{node.id}' is not allowed in model code")
        if isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            for banned in BANNED_ATTR_CHAINS:
                if chain[:len(banned)] == banned:
                    errs.append(f"'{'.'.join(banned)}' is not allowed")
    return sorted(set(errs))
