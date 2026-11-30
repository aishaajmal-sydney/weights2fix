# Weights2Fix: full repair experiment

4 models x 8 fault types x up to 3 seeds (the seed picks which layer is damaged); each case is run with the Claude
agent (50 evaluations) and the data-free statistics rule (plus BatchNorm re-calibration for the bn_stats fault).

Faults: scale_layer (x50), scale_small (x3, subtle), sign_flip, zero_layer (information lost), channel_swap (output
channels permuted), noise (Gaussian, 0.5 x weight spread; information lost), output_bias (final bias shifted, sized
to the model's logits), bn_stats (only in models with BatchNorm).

    python -m weights2fix.patch_faults            # once: adds scale_small and noise
    python -m weights2fix.selftest
    python -m weights2fix.repair_exp plan         # -> results/w2f_repair/plan.json (how many cases)
    python -m weights2fix.repair_exp run --shard 0 --of 2     # and --shard 1 in a second tmux; resumable
    python -m weights2fix.repair_exp test         # hidden test set, once, after the runs
    python -m weights2fix.repair_exp summary      # -> results/w2f_repair/summary.md, cases.csv

Safety: --token_cap 2,000,000 per agent run; --max_usd 150 total (no new agent runs above it).
