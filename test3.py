import torch
from models.brr_mef import BRRMEF

model = BRRMEF(
    inp_channels=3,
    out_channels=3,
    dim=48,
    num_blocks=(2, 2, 3, 3),
    heads=(1, 2, 4, 8),
)

images = torch.randn(2, 5, 3, 128, 128)
mask = torch.tensor([
    [1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1],
], dtype=torch.bool)

out = model(images, mask)

print("pred:", out["pred"].shape)
print("alpha:", out["alpha"].shape)
print("R_ms level1:", out["R_ms"][0].shape)
print("U level1:", out["U"][0].shape)
print("Q level1:", out["Q"][0].shape)
print("W level1:", out["W"][0].shape)
print("F_fuse level4:", out["F_fuse"][3].shape)
print("tv_blur:", out["tv_blur"])