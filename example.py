"""Run a small CPU smoke check: python example.py"""

import torch

from saswa import SASWAConfig, StageConfig, saswa_attention


config = SASWAConfig(
    tile_size=(1, 1, 1),
    stages=(
        StageConfig((1, 1, 1), (3, 1, 1), (1, 3, 1), (1, 1, 3), 1.0, 0.0),
        StageConfig((1, 1, 1), (3, 1, 1), (1, 3, 1), (1, 1, 3), 1.0, 0.5),
        StageConfig((1, 1, 1), (3, 1, 1), (1, 3, 1), (1, 1, 3), 1.0, 1.0),
    ),
    spatial_scale=1.0,
    temporal_scale=1.0,
)

torch.manual_seed(0)
q = torch.randn(1, 2, 4, 4, 4, 8)
k = torch.randn_like(q)
v = torch.randn_like(q)
features = torch.randn(1, 4, 4, 4, 16)
output, info = saswa_attention(q, k, v, features, config, step=0, total_steps=9)
print("output shape:", tuple(output.shape))
print("stage:", info["stage"])
print("selected tile counts per head:", (info["chosen"] > 0).sum(-1).tolist())
print("candidate QK pairs:", info["candidate_qk_pairs"])
print("final QK pairs:", info["final_qk_pairs"])
