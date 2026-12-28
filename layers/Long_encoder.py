import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SimpleMambaBlock(nn.Module):
    """
    A simplified pure-PyTorch Mamba-like SSM block (no mamba_ssm dependency).
    Implements selective scan with time-varying parameters using only PyTorch ops.
    Reference: Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Gu & Dao, 2023)
    """
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        bias=False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        # Input projection
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)
        
        # Depthwise convolution
        if self.d_conv > 0:
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=True,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
            )
        else:
            self.conv1d = nn.Identity()

        self.act = nn.SiLU()

        # Projection for dt, B, C (time-varying)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        
        # dt projection
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        # Initialize dt weights
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        
        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # S4D real initialization for A
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32)
        A = A.unsqueeze(0).repeat(self.d_inner, 1).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        # D parameter
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def forward(self, hidden_states):
        """
        hidden_states: (B, L, D)
        Returns: (B, L, D)
        """
        batch, seqlen, _ = hidden_states.shape

        # Input projection
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)

        # Convolution
        x = x.transpose(-1, -2)  # (B, D, L)
        if self.d_conv > 0:
            x = self.conv1d(x)[..., :seqlen]
        x = self.act(x)
        x = x.transpose(-1, -2)  # (B, L, D)

        # SSM parameters
        x_dbl = self.x_proj(x)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        # dt projection: (B, L, dt_rank) -> (B, L, d_inner)
        dt = self.dt_proj.weight @ dt.transpose(-1, -2)  # (d_inner, dt_rank) @ (dt_rank, B*L) -> (d_inner, B*L)
        dt = dt.transpose(0, 1).reshape(batch, seqlen, self.d_inner)  # (B, L, d_inner)
        dt = F.softplus(dt + self.dt_proj.bias)

        # Discrete SSM
        # A = -exp(A_log) -> (d_inner, d_state)
        A = -torch.exp(self.A_log.float())
        
        # Discretize A: dA = exp(dt * A)
        # dt: (B, L, d_inner), A: (d_inner, d_state) -> dA: (B, L, d_inner, d_state)
        dt_expanded = dt.unsqueeze(-1)  # (B, L, d_inner, 1)
        A_expanded = A.unsqueeze(0).unsqueeze(0)  # (1, 1, d_inner, d_state)
        dA = torch.exp(dt_expanded * A_expanded)  # (B, L, d_inner, d_state)
        
        # B: (B, L, d_state) -> (B, L, d_inner, d_state)
        B_expanded = B.unsqueeze(2)  # (B, L, 1, d_state) -> broadcast to (B, L, d_inner, d_state)
        dB = dt_expanded * B_expanded  # (B, L, d_inner, d_state)

        # Selective scan (sequential)
        # h_t = dA_t * h_{t-1} + dB_t * x_t
        h = torch.zeros(batch, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(seqlen):
            h = dA[:, t] * h + dB[:, t] * x[:, t].unsqueeze(-1)  # (B, d_inner, d_state)
            y_t = (h * C[:, t].unsqueeze(1)).sum(dim=-1)  # (B, d_inner)
            outputs.append(y_t)
        
        y = torch.stack(outputs, dim=1)  # (B, L, d_inner)
        
        # Skip connection with D
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x
        
        # Gate with z
        y = y * self.act(z)
        
        # Output projection
        out = self.out_proj(y)  # (B, L, d_model)
        
        return out


class Long_encoder(nn.Module):
    """
    Long-range encoder using Mamba blocks with patching.
    Input: [Batch, Channel, Input_length]
    Output: [Batch, Channel, d_model, m_patch_num]
    """
    def __init__(self, c_in, long_context_window, target_window,
                 m_patch_len, m_stride, m_layers, d_model,
                 d_ff, norm, dropout, act, pre_norm,
                 d_state, d_conv, fc_dropout, head_dropout, padding_patch,
                 pretrain_head, head_type, individual, revin, affine,
                 subtract_last, verbose, **kwargs):
        super().__init__()
        
        self.c_in = c_in
        self.long_context_window = long_context_window
        self.target_window = target_window
        self.m_patch_len = m_patch_len
        self.m_stride = m_stride
        self.m_layers = m_layers
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout = dropout
        self.padding_patch = padding_patch
        
        # calculate patch number
        self.m_patch_num = int((long_context_window - m_patch_len) / m_stride + 1) + 1 \
            if padding_patch == 'end' else int((long_context_window - m_patch_len) / m_stride + 1)
        
        # Patching: project each patch to d_model
        self.patch_proj = nn.Linear(m_patch_len, d_model)
        
        # Mamba blocks (pure PyTorch)
        self.mamba_layers = nn.ModuleList()
        for _ in range(m_layers):
            self.mamba_layers.append(
                SimpleMambaBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=2,
                )
            )
        
        # Layer normalization
        self.norm_layers = nn.ModuleList()
        for _ in range(m_layers):
            if norm == 'BatchNorm':
                self.norm_layers.append(nn.BatchNorm1d(d_model))
            else:
                self.norm_layers.append(nn.LayerNorm(d_model))
        
        self.dropout_layer = nn.Dropout(dropout)
        
        # Output projection
        self.head = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        """
        Args:
            x: [Batch, Channel, Input_length]
        Returns:
            out: [Batch, Channel, d_model, m_patch_num]
        """
        batch, channel, length = x.shape
        
        # Apply patching independently per channel
        # x: [B, C, L] -> unfold into patches [B, C, patch_num, patch_len]
        patches = x.unfold(dimension=2, size=self.m_patch_len, step=self.m_stride)
        # patches: [B, C, patch_num, patch_len]
        
        # If padding_patch == 'end', pad the last patch
        if self.padding_patch == 'end':
            if patches.shape[2] < self.m_patch_num:
                pad_len = self.m_patch_num - patches.shape[2]
                pad = patches[:, :, -1:, :]  # repeat last patch
                patches = torch.cat([patches, pad], dim=2)
        
        # Project patches to d_model: [B, C, patch_num, d_model]
        out = self.patch_proj(patches)
        
        # Apply Mamba layers
        # Mamba expects [B, L, D] format
        # We need to reshape: [B*C, patch_num, d_model]
        out = out.view(batch * channel, self.m_patch_num, self.d_model)
        
        for i, (mamba_layer, norm_layer) in enumerate(zip(self.mamba_layers, self.norm_layers)):
            residual = out
            out = mamba_layer(out)
            if isinstance(norm_layer, nn.BatchNorm1d):
                out = out.permute(0, 2, 1)  # [B*C, d_model, patch_num]
                out = norm_layer(out)
                out = out.permute(0, 2, 1)  # [B*C, patch_num, d_model]
            else:
                out = norm_layer(out)
            out = self.dropout_layer(out)
            out = out + residual
        
        # Output projection
        out = self.head(out)  # [B*C, patch_num, d_model]
        
        # Reshape back: [B, C, d_model, patch_num]
        out = out.view(batch, channel, self.m_patch_num, self.d_model)
        out = out.permute(0, 1, 3, 2)  # [B, C, d_model, patch_num]
        
        return out
