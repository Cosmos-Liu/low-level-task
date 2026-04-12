import torch
from models.backbones.shared_restormer_encoder import SharedRestormerEncoder
from models.modules.soft_reference import SoftReference
from models.modules.motion_structure_head import MotionStructureHead

images = torch.randn(2, 5, 3, 128, 128)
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

feats = encoder(images)

soft_ref = SoftReference(deepest_channels=384)
ref_out = soft_ref(feats, mask)

ms_head = MotionStructureHead(
    in_channels_list=[48, 96, 192, 384],
    structure_dim_list=[24, 48, 96, 192],
)

ms_out = ms_head(feats, ref_out["ref_feats"], mask)

print("alpha:", ref_out["alpha"].shape)
print("R_ms level1:", ms_out["R_ms"][0].shape)
print("P level4:", ms_out["P"][3].shape)