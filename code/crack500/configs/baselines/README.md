Baselines from Chen et al. that exist in segmentation_models_pytorch.
All use the fixed protocol in configs/experiment.yaml.

PoolingCrack, VM-UNet, TransUNet, SwinUNet and DTrC-Net need their original code:
put each model in a file under configs/baselines/models/<name>.py exposing
`build_model() -> nn.Module` (input [B,3,448,448] -> logits [B,1,448,448]) and add
a config like:
    model: {type: custom, file: configs/baselines/models/poolingcrack.py}
