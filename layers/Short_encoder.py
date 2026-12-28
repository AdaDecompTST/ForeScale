import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding, DataEmbedding_wo_pos


class Short_encoder(nn.Module):
    """
    Short-range encoder using Transformer-style attention with patching.
    Input: [Batch, Channel, Input_length]
    Output: [Batch, Channel, d_model, patch_num]
    """
    def __init__(self, c_in, context_window, target_window,
                 local_ws, patch_len, stride,
                 max_seq_len, n_layers, d_model,
                 n_heads, d_k, d_v, d_ff, norm, attn_dropout,
                 dropout, act, key_padding_mask, padding_var,
                 attn_mask, res_attention, pre_norm, store_attn,
                 pe, learn_pe, fc_dropout, head_dropout, padding_patch,
                 pretrain_head, head_type, individual, revin, affine,
                 subtract_last, verbose, **kwargs):
        super().__init__()
        
        self.c_in = c_in
        self.context_window = context_window
        self.target_window = target_window
        self.patch_len = patch_len
        self.stride = stride
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout
        self.padding_patch = padding_patch
        self.individual = individual
        
        # calculate patch number
        self.patch_num = int((context_window - patch_len) / stride + 1) + 1 \
            if padding_patch == 'end' else int((context_window - patch_len) / stride + 1)
        
        # Patching projection
        self.patch_proj = nn.Linear(patch_len, d_model)
        
        # Positional encoding
        self.W_pos = nn.Parameter(torch.randn(self.patch_num, d_model) * 0.02)
        
        # Transformer encoder layers
        self.encoder_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.encoder_layers.append(
                AttentionLayer(
                    FullAttention(True, factor=5, attention_dropout=attn_dropout, output_attention=False),
                    d_model, n_heads,
                    d_keys=d_k if d_k is not None else d_model // n_heads,
                    d_values=d_v if d_v is not None else d_model // n_heads
                )
            )
            if norm == 'BatchNorm':
                self.norm_layers.append(nn.BatchNorm1d(d_model))
            else:
                self.norm_layers.append(nn.LayerNorm(d_model))
        
        # Feed-forward network
        self.ff_layers = nn.ModuleList()
        self.ff_norm_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.ff_layers.append(
                nn.Sequential(
                    nn.Linear(d_model, d_ff),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_ff, d_model),
                    nn.Dropout(dropout)
                )
            )
            if norm == 'BatchNorm':
                self.ff_norm_layers.append(nn.BatchNorm1d(d_model))
            else:
                self.ff_norm_layers.append(nn.LayerNorm(d_model))
        
        self.dropout_layer = nn.Dropout(dropout)
        
        # Output projection
        self.head = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        """
        Args:
            x: [Batch, Channel, Input_length]
        Returns:
            out: [Batch, Channel, d_model, patch_num]
        """
        batch, channel, length = x.shape
        
        # Apply patching independently per channel
        patches = x.unfold(dimension=2, size=self.patch_len, step=self.stride)
        # patches: [B, C, patch_num, patch_len]
        
        # Handle padding
        if self.padding_patch == 'end':
            if patches.shape[2] < self.patch_num:
                pad = patches[:, :, -1:, :]
                patches = torch.cat([patches, pad], dim=2)
        
        # Project patches to d_model: [B, C, patch_num, d_model]
        out = self.patch_proj(patches)
        
        # Add positional encoding
        out = out + self.W_pos.unsqueeze(0).unsqueeze(0)  # [1, 1, patch_num, d_model]
        
        # Reshape for attention: [B*C, patch_num, d_model]
        out = out.view(batch * channel, self.patch_num, self.d_model)
        
        # Apply Transformer layers
        for attn_layer, norm_layer, ff_layer, ff_norm_layer in zip(
            self.encoder_layers, self.norm_layers, self.ff_layers, self.ff_norm_layers):
            
            # Self-attention with residual
            residual = out
            out = attn_layer(out, out, out, attn_mask=None)
            if isinstance(out, tuple):
                out = out[0]
            if isinstance(norm_layer, nn.BatchNorm1d):
                out = out.permute(0, 2, 1)
                out = norm_layer(out)
                out = out.permute(0, 2, 1)
            else:
                out = norm_layer(out)
            out = out + residual
            
            # FFN with residual
            residual = out
            out = ff_layer(out)
            if isinstance(ff_norm_layer, nn.BatchNorm1d):
                out = out.permute(0, 2, 1)
                out = ff_norm_layer(out)
                out = out.permute(0, 2, 1)
            else:
                out = ff_norm_layer(out)
            out = out + residual
        
        # Output projection
        out = self.head(out)  # [B*C, patch_num, d_model]
        
        # Reshape back: [B, C, d_model, patch_num]
        out = out.view(batch, channel, self.patch_num, self.d_model)
        out = out.permute(0, 1, 3, 2)  # [B, C, d_model, patch_num]
        
        return out
