
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
import math


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = x.squeeze(1)
        x = self.value_embedding(x)
        return self.dropout(x), x.shape[1]


class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = moving_avg(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return trend, seasonal


class ConvNeXtBlock2D(nn.Module):
    def __init__(self, dim, kernel_size=7, expansion=4):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, expansion * dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(expansion * dim, dim, kernel_size=1)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return x + residual


class SimpleEncoder1D(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.norm(x + residual)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, D = x.shape
        q = self.W_q(x).reshape(B, L, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).reshape(B, L, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).reshape(B, L, self.n_heads, self.d_k).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        out = self.W_o(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm1(x)))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class FreqPeriodDetector(nn.Module):
    def __init__(self, top_k=3):
        super().__init__()
        self.top_k = top_k

    def forward(self, x):
        B, T, C = x.shape
        xf = torch.fft.rfft(x, dim=1)
        amp = torch.abs(xf)
        amp_global = amp.mean(dim=[0, 2])
        amp_global[0] = 0
        window_size = min(T // 4, 48)
        if window_size < 2:
            window_size = T // 2
        stride = max(window_size // 2, 1)
        if T >= window_size:
            unfolded = x.unfold(1, window_size, stride)
            xf_local = torch.fft.rfft(unfolded, dim=-1)
            amp_local = torch.abs(xf_local).mean(dim=[0, 2, 3])
        else:
            amp_local = amp_global.clone()
        min_len = min(len(amp_global), len(amp_local))
        freq_score = amp_global[:min_len] * amp_local[:min_len]
        top_k = min(self.top_k, len(freq_score) - 1)
        if top_k <= 0:
            return torch.tensor([max(T // 4, 2)], device=x.device)
        values, indices = torch.topk(freq_score, k=top_k)
        periods = (T / (indices + 1)).long()
        periods = torch.clamp(periods, min=2, max=T // 2)
        return periods


class Seasonal2DBlock(nn.Module):
    def __init__(self, d_model, top_k=3, dropout=0.1):
        super().__init__()
        self.top_k = top_k
        self.convs = nn.ModuleList([
            nn.Sequential(
                ConvNeXtBlock2D(d_model, kernel_size=7, expansion=4),
                ConvNeXtBlock2D(d_model, kernel_size=5, expansion=4)
            ) for _ in range(top_k)
        ])
        self.period_mlp = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for _ in range(top_k)
        ])
        self.freq_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(d_model, top_k),
            nn.Softmax(dim=-1)
        )

    def forward(self, x, periods):
        B, L, C = x.shape
        outputs = []
        for i in range(self.top_k):
            if i < len(periods):
                p = periods[i].item()
                if p < 2 or p > L // 2:
                    outputs.append(x)
                    continue
                pad_len = (p - L % p) % p
                x_pad = F.pad(x, (0, 0, 0, pad_len))
                n_segments = (L + pad_len) // p
                x_2d = x_pad.reshape(B, n_segments, p, C).permute(0, 3, 1, 2)
                x_2d = self.convs[i](x_2d)
                x_1d = x_2d.permute(0, 2, 3, 1).reshape(B, -1, C)
                if pad_len > 0:
                    x_1d = x_1d[:, :L, :]
                x_1d = self.period_mlp[i](x_1d)
                outputs.append(x_1d)
            else:
                outputs.append(x)
        out = torch.stack(outputs, dim=-1)
        gate = self.freq_gate(x.permute(0, 2, 1))
        out = torch.einsum('blcp,bp->blc', out, gate)
        return out


class TrendEncoder(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, k, padding=k // 2)
            for k in [3, 7, 15]
        ])
        self.dilated = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 4, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x_in = x.permute(0, 2, 1)
        outs = [conv(x_in) for conv in self.convs]
        outs.append(self.dilated(x_in))
        out = torch.cat(outs, dim=1).permute(0, 2, 1)
        out = self.fusion(out)
        return self.norm(out + x)


class TimesBlock_Improved(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.k = configs.top_k
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.decomp = SeriesDecomp(configs.moving_avg)
        self.freq_detector = FreqPeriodDetector(top_k=self.k)
        self.trend_encoder = TrendEncoder(self.d_model, configs.d_ff, self.dropout)
        self.seasonal_encoder = Seasonal2DBlock(self.d_model, self.k, self.dropout)
        self.residual_encoder = SimpleEncoder1D(self.d_model, configs.d_ff, self.dropout)
        self.transformer = TransformerBlock(self.d_model, n_heads=8, d_ff=configs.d_ff, dropout=self.dropout)
        self.fusion_weights = nn.Parameter(torch.ones(4) / 4)

    def forward(self, x):
        B, T, N = x.size()
        trend, seasonal = self.decomp(x)
        residual = x - trend - seasonal
        trend_out = self.trend_encoder(trend)
        periods = self.freq_detector(seasonal)
        seasonal_out = self.seasonal_encoder(seasonal, periods)
        residual_out = self.residual_encoder(residual)
        global_out = self.transformer(x)
        w = torch.softmax(self.fusion_weights, dim=0)
        out = (w[0] * trend_out + w[1] * seasonal_out +
               w[2] * residual_out + w[3] * global_out)
        return out + x


class Model(nn.Module):
    def __init__(self, configs, patch_len=16, stride=8):
        super().__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.patch_len = patch_len
        self.stride = stride
        padding = stride
        self.patch_embedding = PatchEmbedding(
            configs.d_model, patch_len, stride, padding, configs.dropout)
        self.model = nn.ModuleList([TimesBlock_Improved(configs) for _ in range(configs.e_layers)])
        self.norm = nn.LayerNorm(configs.d_model)
        self.patch_num = int((configs.seq_len - patch_len) / stride + 2)
        self.head_nf = configs.d_model * self.patch_num
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.dropout)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev
        x_enc = x_enc.permute(0, 2, 1)
        B, M, L = x_enc.shape
        x_enc = x_enc.reshape(B * M, L)
        enc_out, n_patches = self.patch_embedding(x_enc)
        for block in self.model:
            enc_out = block(enc_out)
        enc_out = self.norm(enc_out)
        enc_out = enc_out.reshape(B, M, n_patches, self.d_model)
        enc_out = enc_out.permute(0, 1, 3, 2)
        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        return None
