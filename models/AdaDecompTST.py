import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft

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

def Adaptive_Freq_Period(x):
    B, T, C = x.shape
    xf_global = torch.fft.rfft(x, dim=1)
    amp_global = torch.abs(xf_global).mean(dim=[0, 2])
    amp_global[0] = 0
    window_size = min(T // 4, 48)
    if window_size < 2:
        window_size = T // 2
    x_unfold = x.unfold(1, window_size, window_size // 2)
    xf_local = torch.fft.rfft(x_unfold, dim=2)
    amp_local = torch.abs(xf_local).mean(dim=[0, 1, 3])
    amp_local_pad = F.pad(amp_local, (0, max(0, len(amp_global) - len(amp_local))), value=0)[:len(amp_global)]
    freq_score = amp_global * amp_local_pad
    period_weights = F.softmax(freq_score, dim=0)
    return period_weights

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
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim)
        self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, expansion*dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(expansion*dim, dim, kernel_size=1)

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

class FreqWeightModule(nn.Module):
    def __init__(self, d_model, freq_bins):
        super().__init__()
        self.fc = nn.Linear(freq_bins, d_model)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, weights):
        gate = self.fc(weights.unsqueeze(0))
        gate = self.sigmoid(gate)
        gate = gate.unsqueeze(0)
        return x * gate

class TimesBlock_Optimized(nn.Module):
    def __init__(self, configs, patch_num):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.k = configs.top_k
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.freq_bins = patch_num // 2 + 1

        self.decomp = SeriesDecomp(configs.moving_avg)
        self.trend_encoder = nn.Sequential(
            nn.Linear(self.d_model, configs.d_ff),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(configs.d_ff, self.d_model)
        )
        self.seasonal_conv = nn.Sequential(
            ConvNeXtBlock2D(self.d_model, kernel_size=7, expansion=4),
            ConvNeXtBlock2D(self.d_model, kernel_size=7, expansion=4)
        )
        self.freq_weight = FreqWeightModule(self.d_model, self.freq_bins)
        self.bias_encoder = SimpleEncoder1D(self.d_model, configs.d_ff, self.dropout)
        self.bias_param = nn.Parameter(torch.zeros(1, 1, self.d_model))
        self.fusion_weights = nn.Parameter(torch.ones(2) / 2, requires_grad=True)

    def forward(self, x):
        B, T, N = x.size()
        trend, seasonal = self.decomp(x)
        trend_out = self.trend_encoder(trend)

        weights = Adaptive_Freq_Period(seasonal)
        seasonal_weighted = self.freq_weight(seasonal, weights)

        seasonal_2d = seasonal_weighted.unsqueeze(2)
        seasonal_2d = seasonal_2d.permute(0, 3, 1, 2)
        seasonal_out = self.seasonal_conv(seasonal_2d).squeeze(-1).permute(0, 2, 1)

        bias = self.bias_param.expand(B, T, -1)
        bias_out = self.bias_encoder(bias)

        w = torch.softmax(self.fusion_weights, dim=0)
        out = w[0] * trend_out + w[1] * seasonal_out + bias_out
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

        self.patch_num = int((configs.seq_len - patch_len) / stride + 2)

        self.model = nn.ModuleList([TimesBlock_Optimized(configs, self.patch_num) for _ in range(configs.e_layers)])
        self.norm = nn.LayerNorm(configs.d_model)

        self.head_nf = configs.d_model * self.patch_num

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                    head_dropout=configs.dropout)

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