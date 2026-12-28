"""
TSLab - GRU for Time Series
门控循环单元时序预测模型

Copyright (c) 2024 TSLab
Based on TSLib (Time Series Library) Copyright (c) 2021 THUML @ Tsinghua University
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    """
    GRU for time series forecasting, imputation, anomaly detection, and classification.
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in

        d_model = getattr(configs, 'd_model', 128)
        e_layers = getattr(configs, 'e_layers', 2)
        dropout = getattr(configs, 'dropout', 0.1)
        self.num_class = getattr(configs, 'num_class', 0)

        self.gru = nn.GRU(
            input_size=self.enc_in,
            hidden_size=d_model,
            num_layers=e_layers,
            batch_first=True,
            dropout=dropout if e_layers > 1 else 0,
        )

        # 任务头
        self.projection = nn.Linear(d_model, self.pred_len * self.enc_in)
        self.impute_projection = nn.Linear(d_model, self.seq_len * self.enc_in)
        self.anomaly_projection = nn.Linear(d_model, self.seq_len * self.enc_in)

        if self.num_class > 0:
            self.classification_head = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, self.num_class)
            )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'classification':
            return self.classification(x_enc)
        elif self.task_name == 'anomaly_detection':
            return self.anomaly_detection(x_enc)
        elif self.task_name == 'imputation':
            return self.imputation(x_enc, mask)
        else:
            return self.forecast(x_enc)

    def _encode(self, x):
        _, h_n = self.gru(x)
        return h_n[-1]  # (B, d_model)

    def forecast(self, x_enc):
        features = self._encode(x_enc)
        output = self.projection(features)
        return output.reshape(output.size(0), self.pred_len, self.enc_in)

    def imputation(self, x_enc, mask=None):
        features = self._encode(x_enc)
        output = self.impute_projection(features)
        return output.reshape(output.size(0), self.seq_len, self.enc_in)

    def anomaly_detection(self, x_enc):
        features = self._encode(x_enc)
        output = self.anomaly_projection(features)
        return output.reshape(output.size(0), self.seq_len, self.enc_in)

    def classification(self, x_enc):
        features = self._encode(x_enc)
        return self.classification_head(features)
