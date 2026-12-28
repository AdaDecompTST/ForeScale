import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import numpy as np


class series_decomp(nn.Module):
    """
    Series decomposition block using Local Wavelet Transform (LWT)
    Decomposes the input into residual (seasonal) and trend components.
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        """
        Args:
            x: [Batch, Seq_len, Channel]
        Returns:
            res: [Batch, Seq_len, Channel] - seasonal/residual component
            trend: [Batch, Seq_len, Channel] - trend component
        """
        # Moving average for trend extraction
        # x is [B, L, C], need [B, C, L] for AvgPool1d
        x_perm = x.permute(0, 2, 1)  # [B, C, L]
        
        # Get kernel size (AvgPool1d stores it as a tuple)
        ks = self.moving_avg.kernel_size
        if isinstance(ks, tuple):
            ks = ks[0]
        
        # Pad sequence
        front = x_perm[:, :, 0:1].repeat(1, 1, (ks - 1) // 2)
        end = x_perm[:, :, -1:].repeat(1, 1, (ks - 1) // 2)
        x_padded = torch.cat([front, x_perm, end], dim=2)
        
        trend = self.moving_avg(x_padded)  # [B, C, L]
        trend = trend.permute(0, 2, 1)  # [B, L, C]
        res = x - trend  # residual/seasonal
        
        return res, trend
