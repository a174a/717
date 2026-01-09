import torch
import torch.nn as nn

class FuzzyMembershipReweight(nn.Module):
    """
    Fuzzy Membership Reweighting
    输入:  [B, T, D]
    输出:  [B, T, D]
    """
    def __init__(self, d_model):
        super().__init__()

        # 学习模糊隶属度 μ ∈ (0,1)
        self.membership_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: embedding features
        """
        mu = self.membership_net(x)   # [B, T, D]
        if not hasattr(self, "_printed"):
            print("[DEBUG] Fuzzy μ mean =", mu.mean().item(),
               "min =", mu.min().item(),
               "max =", mu.max().item())
            self._printed = True
        return x * mu                 # 模糊加权
