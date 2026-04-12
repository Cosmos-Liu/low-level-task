# models/modules/motion_structure_head.py

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nspd import NSPDUnit


def cosine_similarity_map(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Channel-wise cosine similarity map.

    Inputs:
        x: [B, C, H, W]
        y: [B, C, H, W]

    Output:
        sim: [B, 1, H, W]
    """
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch in cosine_similarity_map: {x.shape} vs {y.shape}")

    x = F.normalize(x, p=2, dim=1, eps=eps)
    y = F.normalize(y, p=2, dim=1, eps=eps)
    sim = (x * y).sum(dim=1, keepdim=True)
    return sim


class MotionBranch(nn.Module):
    """
    Predict motion inconsistency / ghost risk map.
    Input: concat([F_i, F_ref, F_i - F_ref])  -> [B, 3C, H, W]
    Output: [B, 1, H, W]
    """

    def __init__(self, in_channels: int, hidden_channels: Optional[int] = None, bias: bool = False) -> None:
        super().__init__()
        if hidden_channels is None:
            hidden_channels = max(in_channels, 32)

        self.body = nn.Sequential(
            nn.Conv2d(in_channels * 3, hidden_channels, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, padding=0, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class ScaleMotionStructureBlock(nn.Module):
    """
    One-scale motion-structure block.

    Input:
        feat_i   : [B, C, H, W]
        feat_ref : [B, C, H, W]

    Output dict:
        B, D, S, G, M, C, P, R_ms
    """

    def __init__(
        self,
        in_channels: int,
        structure_dim: Optional[int] = None,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
        lambda_m: float = 1.0,
        lambda_c: float = 1.0,
        lambda_g: float = 1.0,
    ) -> None:
        super().__init__()

        self.lambda_m = lambda_m
        self.lambda_c = lambda_c
        self.lambda_g = lambda_g

        self.nspd = NSPDUnit(
            in_channels=in_channels,
            structure_dim=structure_dim,
            bias=bias,
            layer_norm_type=layer_norm_type,
        )
        self.motion_branch = MotionBranch(
            in_channels=in_channels,
            hidden_channels=max(in_channels, 32),
            bias=bias,
        )

    def forward(self, feat_i: torch.Tensor, feat_ref: torch.Tensor) -> Dict[str, torch.Tensor]:
        if feat_i.ndim != 4 or feat_ref.ndim != 4:
            raise ValueError(
                f"ScaleMotionStructureBlock expects 4D tensors, got {tuple(feat_i.shape)} and {tuple(feat_ref.shape)}"
            )
        if feat_i.shape != feat_ref.shape:
            raise ValueError(f"Shape mismatch: {feat_i.shape} vs {feat_ref.shape}")

        # NSPD decomposition
        cur = self.nspd(feat_i)
        ref = self.nspd(feat_ref)

        B_i = cur["B"]   # [B, C, H, W]
        D_i = cur["D"]   # [B, C, H, W]
        S_i = cur["S"]   # [B, Cs, H, W]
        G_i = cur["G"]   # [B, 1, H, W]

        S_ref = ref["S"] # [B, Cs, H, W]

        # Motion inconsistency
        motion_in = torch.cat([feat_i, feat_ref, feat_i - feat_ref], dim=1)
        M_i = self.motion_branch(motion_in)          # [B, 1, H, W]

        # Structural consistency
        C_i = cosine_similarity_map(S_i, S_ref)      # [B, 1, H, W]

        # Gain-aware structure aggregation
        P_i = G_i * B_i + C_i * D_i                  # [B, C, H, W]

        # Final motion-structure reliability
        R_ms = torch.sigmoid(
            self.lambda_m * M_i +
            self.lambda_c * C_i +
            self.lambda_g * G_i
        )                                            # [B, 1, H, W]

        return {
            "B": B_i,
            "D": D_i,
            "S": S_i,
            "G": G_i,
            "M": M_i,
            "C": C_i,
            "P": P_i,
            "R_ms": R_ms,
        }


class MotionStructureHead(nn.Module):
    """
    Multi-scale Motion-Structure Head for variable-length exposure sets.

    Inputs:
        feats     : list of multi-scale features
                    [F1, F2, F3, F4], each Fl: [B, N, C_l, H_l, W_l]
        ref_feats : list of reference features
                    [R1, R2, R3, R4], each Rl: [B, C_l, H_l, W_l]
        mask      : [B, N] or None

    Outputs:
        {
            "B":    [B_l], list of [B, N, C_l, H_l, W_l]
            "D":    [D_l], list of [B, N, C_l, H_l, W_l]
            "S":    [S_l], list of [B, N, Cs_l, H_l, W_l]
            "G":    [G_l], list of [B, N, 1, H_l, W_l]
            "M":    [M_l], list of [B, N, 1, H_l, W_l]
            "C":    [C_l], list of [B, N, 1, H_l, W_l]
            "P":    [P_l], list of [B, N, C_l, H_l, W_l]
            "R_ms": [R_l], list of [B, N, 1, H_l, W_l]
        }
    """

    def __init__(
        self,
        in_channels_list: List[int],
        structure_dim_list: Optional[List[int]] = None,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
        lambda_m: float = 1.0,
        lambda_c: float = 1.0,
        lambda_g: float = 1.0,
    ) -> None:
        super().__init__()

        self.num_scales = len(in_channels_list)

        if structure_dim_list is None:
            structure_dim_list = [max(c // 2, 16) for c in in_channels_list]
        if len(structure_dim_list) != self.num_scales:
            raise ValueError("structure_dim_list must have the same length as in_channels_list")

        self.blocks = nn.ModuleList([
            ScaleMotionStructureBlock(
                in_channels=in_channels_list[i],
                structure_dim=structure_dim_list[i],
                bias=bias,
                layer_norm_type=layer_norm_type,
                lambda_m=lambda_m,
                lambda_c=lambda_c,
                lambda_g=lambda_g,
            )
            for i in range(self.num_scales)
        ])

    @staticmethod
    def _apply_mask(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """
        x: [B, N, C, H, W] or [B, N, 1, H, W]
        mask: [B, N]
        """
        if mask is None:
            return x
        if mask.dtype != torch.bool:
            mask = mask.bool()
        return x * mask[:, :, None, None, None].float()

    def forward(
        self,
        feats: List[torch.Tensor],
        ref_feats: List[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, List[torch.Tensor]]:
        if len(feats) != self.num_scales or len(ref_feats) != self.num_scales:
            raise ValueError(
                f"Expected {self.num_scales} scales, got {len(feats)} feats and {len(ref_feats)} ref_feats"
            )

        out_B, out_D, out_S = [], [], []
        out_G, out_M, out_C = [], [], []
        out_P, out_R = [], []

        for scale_idx, (feat_l, ref_l, block) in enumerate(zip(feats, ref_feats, self.blocks)):
            if feat_l.ndim != 5:
                raise ValueError(f"Feature at scale {scale_idx} should be [B, N, C, H, W], got {tuple(feat_l.shape)}")
            if ref_l.ndim != 4:
                raise ValueError(f"Reference at scale {scale_idx} should be [B, C, H, W], got {tuple(ref_l.shape)}")

            b, n, c, h, w = feat_l.shape

            # Flatten exposure dimension
            feat_flat = feat_l.view(b * n, c, h, w)
            ref_expand = ref_l[:, None].expand(b, n, c, h, w).contiguous().view(b * n, c, h, w)

            block_out = block(feat_flat, ref_expand)

            # Reshape back to [B, N, ...]
            B_i = block_out["B"].view(b, n, c, h, w)
            D_i = block_out["D"].view(b, n, c, h, w)

            s_channels = block_out["S"].shape[1]
            S_i = block_out["S"].view(b, n, s_channels, h, w)

            G_i = block_out["G"].view(b, n, 1, h, w)
            M_i = block_out["M"].view(b, n, 1, h, w)
            C_i = block_out["C"].view(b, n, 1, h, w)
            P_i = block_out["P"].view(b, n, c, h, w)
            R_i = block_out["R_ms"].view(b, n, 1, h, w)

            # Apply exposure mask to padded items
            B_i = self._apply_mask(B_i, mask)
            D_i = self._apply_mask(D_i, mask)
            S_i = self._apply_mask(S_i, mask)
            G_i = self._apply_mask(G_i, mask)
            M_i = self._apply_mask(M_i, mask)
            C_i = self._apply_mask(C_i, mask)
            P_i = self._apply_mask(P_i, mask)
            R_i = self._apply_mask(R_i, mask)

            out_B.append(B_i)
            out_D.append(D_i)
            out_S.append(S_i)
            out_G.append(G_i)
            out_M.append(M_i)
            out_C.append(C_i)
            out_P.append(P_i)
            out_R.append(R_i)

        return {
            "B": out_B,
            "D": out_D,
            "S": out_S,
            "G": out_G,
            "M": out_M,
            "C": out_C,
            "P": out_P,
            "R_ms": out_R,
        }


if __name__ == "__main__":
    feats = [
        torch.randn(2, 5, 48, 128, 128),
        torch.randn(2, 5, 96, 64, 64),
        torch.randn(2, 5, 192, 32, 32),
        torch.randn(2, 5, 384, 16, 16),
    ]
    ref_feats = [
        torch.randn(2, 48, 128, 128),
        torch.randn(2, 96, 64, 64),
        torch.randn(2, 192, 32, 32),
        torch.randn(2, 384, 16, 16),
    ]
    mask = torch.tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1],
    ], dtype=torch.bool)

    head = MotionStructureHead(
        in_channels_list=[48, 96, 192, 384],
        structure_dim_list=[24, 48, 96, 192],
    )

    out = head(feats, ref_feats, mask)
    for k, v in out.items():
        print(k)
        for i, t in enumerate(v, 1):
            print(f"  level {i}: {tuple(t.shape)}")