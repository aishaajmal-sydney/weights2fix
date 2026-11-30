# Weights2Fix round 2 (installed over the 8 Nov code)

Three experiments, each resumable, with a spending cap (no new Claude runs above it):

| Experiment | Jobs | Claude runs | Cap | Output |
|---|---|---|---|---|
| quant: 4-bit and 3-bit weights (realistic edge damage) | 32 | 16 | US$60 | results/w2f_quant |
| improve: general and targeted, split validation | 20 | 16 | US$60 | results/w2f_improve |
| compress: 3 models over the edge limit -> <= 8 GFLOPs and <= 5 M params | 9 | 3 | US$80 | results/w2f_compress |

    python -m weights2fix.selftest2                        # first: must end with ROUND-2 SELF-TEST PASSED
    python -m weights2fix.round2 list --exp quant          # see the jobs
    python -m weights2fix.round2 run --exp quant --shard 0 --of 2     # and shard 1, each in its own tmux
    python -m weights2fix.round2 test --exp quant          # after both shards say done
    python -m weights2fix.round2 summary --exp quant
    python -m weights2fix.analysis_position                # repair success by fault position (no new runs)

Never start a second copy of a shard that is still running.
