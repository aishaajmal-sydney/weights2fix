# Brief2Model v5: "converge, then refine" (design fixed 11 Nov 2026, before any v5 run)

## Why (from the v3/v4 log analysis)
- Breadth over depth: v3/v4 teams tried 12-19 designs and spent 5-8 runs on the line they submitted; the single agent
  refined one family for ~26 runs.
- Decisions inside the noise: changes were accepted/rejected on single-seed gaps (e.g. +0.66 mDS) smaller than
  run-to-run noise (+-1-1.5 mDS); 13 of 16 one-change refinements did not beat their parent (fixed_v4 t03).
- MAST: few real coordination failures (4-8 per search, low severity).

## Design: 2 x 2, 3 searches per group, edge scenario, same brief, budget (24 GPU-h, 30 runs), protocol and selection
| | (a) 3 families fixed in advance | (b) agents choose <= 3 families |
|---|---|---|
| Team v5 | fixed_v5a | fixed_v5b |
| Single agent v5 | single_v5a | single_v5b |

Rules identical for team and single agent (only the team structure differs):
1. Explore <= 25% of the GPU budget; at most 3 families.
2. Forced commit by 25% (automatic otherwise), never reopened; the committed design is the HEAD.
3. Refine on one line: every new design has the HEAD as parent; bundles of 2-4 related changes.
4. Noise gate: a refinement replaces the head if it beats it by >= 1.5 mDS (one seed) or >= 0.5 mDS averaged over
   two seeds; a positive gain below 1.5 unlocks one confirmation seed (refinement and, if needed, head).
5. Team only: in the refinement phase only designer_a (lead designer) proposes; designer_b and designer_c advise
   (one critique each per draft); designer_a may revise once. Verifier, analyst and literature specialist as in v4.

Fixed families (option a), the designs behind the best earlier test results, one of them found by a team:
- A: compact residual U-Net (unetlite6, single v1 t04: 68.76 test mDS, 0.18 M)
- B: inverted-residual U-Net with pyramid context (lite_unet11, single v4 t02: 68.84, 1.85 M)
- C: depthwise-separable U-Net with strip pooling (c_dsunet_strip, fixed v4 t01: 67.88, 0.19 M)
(lcunet7, 68.35, not used: same inverted-residual family as B.)

## Questions and analysis (decided now)
1. Team vs single (rows), 2. fixed vs chosen families (columns), 3. interaction (Elyas's hypothesis: fixing families
helps the team more). Final test mDS (3 seeds per search), Welch tests per contrast, plus why_team depth metrics
(runs on the submitted line). All versions (v1, v3, v4, v5) are reported. With 3 searches per group only large
effects (~3 mDS) are detectable; stage 2 (more searches) only if a contrast looks promising.
Cost: ~12-13 KSU (12 x 24 GPU-h + final tests) of 23 KSU available.
