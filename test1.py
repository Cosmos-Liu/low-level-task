from models.backbones.shared_restormer_encoder import SharedRestormerEncoder
from models.modules.soft_reference import SoftReference
import torch

x = torch.randn(2, 5, 3, 128, 128)
mask = torch.tensor([
    [1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1],
], dtype=torch.bool)

encoder = SharedRestormerEncoder(
    inp_channels=3,
    dim=48,
    num_blocks=(2, 2, 3, 3),
    heads=(1, 2, 4, 8),
)

feats = encoder(x)
soft_ref = SoftReference(deepest_channels=384)
out = soft_ref(feats, mask)

print(out["alpha"].shape)            # [2, 5]
print(out["ref_feats"][0].shape)     # [2, 48, 128, 128]
print(out["ref_feats"][3].shape)     # [2, 384, 16, 16]