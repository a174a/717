# mamba_fuzzy.py
import torch
import torch.nn as nn
from mamba_ssm.modules.mamba_simple import Mamba
from layers.Fuzzy import FuzzyMembershipReweight


class FuzzyMamba(nn.Module):
    def __init__(self,
                 d_model,
                 d_state=16,
                 d_conv=4,
                 expand=1):
        super().__init__()

        self.fuzzy = FuzzyMembershipReweight(d_model)

        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

    def forward(self, x):
        """
        x: [B, T, D]
        """
        x_fuzzy = self.fuzzy(x)     # ⭐ fuzzy 注入点（SSM 前）
        y = self.mamba(x_fuzzy)    # ⭐ 完整原生 Mamba

        return y
