# Weights2Fix on the 10 packed datasets (Nov 2026)

Installed inside b2m-multiclass (it uses that repo's multi-class pipeline); the CRACK500 study in crack-metaagent is
untouched. Changes from the CRACK500 version:

- core.Scorer() picks PackedScorer for packed data: 768x768 tiles, argmax over C classes, mDS = per-image mean Dice
  over classes present, mIoU over the dataset. Validation = W2F_VAL_TILES (default 200) evenly spaced tiles; test =
  the whole test split. Image-condition changes use RNG (seed, global tile id).
- error_profile (multi-class): per-class recall / precision / IoU, top confusions, false alarms of absent classes,
  missed classes, boundary errors, worst tiles. view_predictions: image | label | prediction | errors in class colours.
- faults: the output layer is never a layer-fault target; output_bias raises the bias of the class the network
  predicts most, so it predicts that class almost everywhere.
- baselines: logit_bias_tune (one offset per class, written into the output bias) replaces threshold tuning;
  magnitude pruning and the agent's pruning tools never remove the output layer's class channels.
- the agent's prompt describes the dataset, the classes, argmax and the multi-class metric.
- multi.py: all five tasks on every dataset (41 cases per dataset, 16 of them agent runs), resumable, with check /
  list / run / status / test / summary. scripts/w2f_mc_launch.sh wraps it.
