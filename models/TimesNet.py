import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft

class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        if self.contiguous: return x.transpose(*self.dims).contiguous()
        else: return x.transpose(*self.dims)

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

class AdaptiveFreqWeight(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model//4),
            nn.GELU(),
            nn.Linear(d_model//4, d_model),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        weight = self.fc(x.mean(dim=1, keepdim=True))
        return x * weight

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

class LightConvNeXt1D(nn.Module):
    def __init__(self, dim, kernel_size=7, expansion=4):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size//2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, expansion*dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(expansion*dim, dim)

    def forward(self, x):
        residual = x
        x = self.dwconv(x.transpose(1,2)).transpose(1,2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return x + residual

class SimpleEncoder1D(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(x + self.fc(x))

class TimesBlock_Improved(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.decomp = SeriesDecomp(configs.moving_avg)
        self.trend_encoder = SimpleEncoder1D(configs.d_model, configs.d_ff, configs.dropout)
        self.freq_weight = AdaptiveFreqWeight(configs.d_model)
        self.seasonal_conv = nn.Sequential(
            LightConvNeXt1D(configs.d_model),
            LightConvNeXt1D(configs.d_model)
        )
        self.random_encoder = SimpleEncoder1D(configs.d_model, configs.d_ff, configs.dropout)
        self.fusion_weights = nn.Parameter(torch.ones(3)/3, requires_grad=True)

    def forward(self, x):
        B, T, N = x.size()
        trend, seasonal = self.decomp(x)
        seasonal = self.freq_weight(seasonal)
        trend_out = self.trend_encoder(trend)
        seasonal_out = self.seasonal_conv(seasonal)
        random_out = self.random_encoder(x - trend - seasonal)
        w = torch.softmax(self.fusion_weights, 0)
        out = w[0]*trend_out + w[1]*seasonal_out + w[2]*random_out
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
        self.patch_embedding = PatchEmbedding(configs.d_model, patch_len, stride, padding, configs.dropout)
        self.model = nn.ModuleList([TimesBlock_Improved(configs) for _ in range(configs.e_layers)])
        self.norm = nn.LayerNorm(configs.d_model)
        self.patch_num = int((configs.seq_len - patch_len) / stride + 2)
        self.head_nf = configs.d_model * self.patch_num
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.dropout)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True) + 1e-5)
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
        
        dec_out = self.head(enc_out).permute(0, 2, 1)
        
        dec_out = dec_out * stdev.repeat(1, self.pred_len, 1)
        dec_out = dec_out + means.repeat(1, self.pred_len, 1)
        
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        return None