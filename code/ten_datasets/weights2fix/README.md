# Weights2Fix

An LLM agent (Claude) repairs, compresses or improves a trained Brief2Model network by editing its weights.
Gradient training is not allowed. The plan is in the Weights2Fix research plan document.

| File | Purpose |
|---|---|
| core.py | load checkpoints, score on val/test, layer and activation statistics, efficiency |
| sandbox.py | runs the agent's weight-editing code: no gradients, training, files or system access |
| faults.py | 6 planted fault types for task 1 (spec hidden from the agent) |
| baselines.py | non-LLM baselines: BatchNorm recalibration, norm-outlier reset, magnitude pruning, weight soup |
| agent.py | the Claude agent, its tools and evaluation budget; versions are replayable edit scripts |
| run.py | one experiment (agent or baseline), validation only |
| test_eval.py | scores finished experiments ONCE on the hidden test set |
| selftest.py | offline check of everything (synthetic data, mock client) |

The agent runs on the persistent session, which has internet but no GPU, so scoring runs on CPU.
