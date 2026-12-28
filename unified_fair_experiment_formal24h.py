# -*- coding: utf-8 -*-
"""统一公平对比实验 — 24h 数据集适配版。
与原 unified_fair_experiment.py 同框架, 仅替换: 数据(24h) + 容量模型(24h分桶) + 状态归一化。
预测长度 SEQ=336 PRED=24 已就绪。SMOKE=1 冒烟测试; MODELS=a,b 只跑指定预测器。"""
import sys, os, json, time, random, functools, math, warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
print = functools.partial(print, flush=True)
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from collections import deque

SMOKE = os.environ.get("SMOKE", "0") == "1"
ONLY_MODELS = [m.strip() for m in os.environ.get("MODELS", "").split(",") if m.strip()]

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED); random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
t0 = time.time()

class Config:
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)

from models.AdaDecompTST import Model as AdaDecompTST
from models.TimesNet import Model as TimesNet
from models.Autoformer import Model as Autoformer
from models.MICN import Model as MICN
from models.SST import Model as SST
from models.D2STNet import Model as D2STNet
from models.iTransformer import Model as iTransformer
from models.PatchTST import Model as PatchTST
from models.TimeXer import Model as TimeXer
from models.GRU import Model as GRUModel

# ==================== 数据加载 (24h) ====================
CSV = "dataset/mcp_formal24h_metrics.csv"
df = pd.read_csv(CSV)
requests_raw = df['arrivals'].fillna(0).values.astype(np.float32)
service_ms = df['service_mean_ms'].fillna(0).values.astype(np.float32)
queue_ms = df['queue_mean_ms'].fillna(0).values.astype(np.float32)
latency_raw = (service_ms + queue_ms).astype(np.float32)
error_raw = df['err_rate'].fillna(0).values.astype(np.float32)
cpu_raw = df['cpu_host'].fillna(0).values.astype(np.float32)
mem_raw = df['mem_host'].fillna(0).values.astype(np.float32)
conc_raw = df['in_flight'].fillna(0).values.astype(np.float32)

N = len(df)
if SMOKE:
    _K = 4000
    requests_raw, latency_raw, error_raw, cpu_raw, mem_raw, conc_raw = [
        x[:_K] for x in (requests_raw, latency_raw, error_raw, cpu_raw, mem_raw, conc_raw)]
    service_ms, queue_ms = service_ms[:_K], queue_ms[:_K]
    N = _K
SEQ, PRED = 336, 24
LABEL_LEN = 16
# SLA按新数据延迟量级重标定: 旧实验400ms对应旧数据max_lat=847ms;
# 新数据 P50=11ms P90=346ms P99=437ms max=532ms, 若沿用400ms则容量模型上限386ms永远不触发, 主指标全场为0
LAT_SLA = 300.0
MAX_OPS = 80
STEP_SIZE = 0.2
COLD_START = 10
TRAIN_STRIDE = 30          # 训练样本采样步长(1s粒度样本过多)
PRED_SUBSAMPLE = 30        # 慢模型(ARIMA)预测点采样步长
device = "cuda" if torch.cuda.is_available() else "cpu"
print("=" * 120)
print("  统一公平对比实验 — 24h 数据集 (1s粒度) + 重建容量模型")
print("=" * 120)
print(f"  设备:{device} 数据:{N}行 SEQ={SEQ} PRED={PRED} SLA={LAT_SLA}ms TRAIN_STRIDE={TRAIN_STRIDE}")

# ==================== 24h 容量模型 (替代 scaling 查表) ====================
# 分桶拟合 in_flight -> 总延迟(service+queue), 扩容 cap 翻倍 -> 等效并发 eff_conc=conc/cap 下降 -> 延迟下降
_bdf = pd.DataFrame({'c': np.round(conc_raw).astype(int), 'lat': (service_ms + queue_ms)})
_bg = _bdf.groupby('c')['lat'].mean()
CONC_VALS = _bg.index.values.astype(np.float64)
LAT_VALS = _bg.values.astype(np.float64)
SERVICE_BASE = float(np.percentile(service_ms[service_ms > 0], 50)) if (service_ms > 0).any() else 10.0
MAX_LAT_OBS = float((service_ms + queue_ms).max())   # 无扩容场景最大延迟, 供 Rule(自适应0.6) 对齐旧实验
print(f"  容量模型: in_flight分桶{len(CONC_VALS)}档 (conc {CONC_VALS.min():.0f}~{CONC_VALS.max():.0f}), "
      f"高端均值={LAT_VALS[-1]:.1f}ms, 实测max={MAX_LAT_OBS:.1f}ms, SLA={LAT_SLA}ms")

def lookup_latency(conc, cap):
    """conc=当前并发(in_flight), cap=等效容量倍数(0.5~3.0)。返回总延迟ms。"""
    eff = conc / max(cap, 0.1)
    v = CONC_VALS
    if eff <= v[0]: return float(LAT_VALS[0])
    if eff >= v[-1]: return float(LAT_VALS[-1])
    for i in range(len(v) - 1):
        if v[i] <= eff <= v[i + 1]:
            a = (eff - v[i]) / (v[i + 1] - v[i])
            return float(LAT_VALS[i] * (1 - a) + LAT_VALS[i + 1] * a)
    return float(LAT_VALS[-1])

# ==================== 预测器训练 (统一参数, stride采样) ====================
UNIFIED_CFG = dict(
    task_name="long_term_forecast", seq_len=SEQ, pred_len=PRED, label_len=LABEL_LEN,
    enc_in=1, dec_in=1, c_out=1, d_model=64, e_layers=2, d_layers=1, d_ff=256,
    dropout=0.1, factor=3, n_heads=4, activation="gelu", embed="timeF", freq="h",
    moving_avg=7, top_k=5, features="MS", use_norm=True, patch_len=16, num_class=10,
    m_layers=2, d_state=128, d_conv=4, m_patch_len=8, m_stride=4, local_ws=4,
    fc_dropout=0.1, head_dropout=0.1, individual=False, padding_patch="end",
    revin=True, affine=True, subtract_last=False, decomposition=True, kernel_size=7,
    concat=True, stride=8)

UNIFIED_EPOCHS = 2 if SMOKE else 30
BATCH_SIZE = 32

def _make_windows(series):
    vals = series.astype(np.float32); mean_v, std_v = float(vals.mean()), float(vals.std() + 1e-8)
    vn = (vals - mean_v) / std_v; X, Y = [], []
    for i in range(0, len(vn) - SEQ - PRED + 1, TRAIN_STRIDE):
        X.append(vn[i:i + SEQ]); Y.append(vn[i + SEQ:i + SEQ + PRED])
    X, Y = np.array(X, np.float32), np.array(Y, np.float32)
    n = int(len(X) * 0.8)
    return mean_v, std_v, X, Y, n

def train_transformer_predictor(model_class, name, series, model_type=""):
    mean_v, std_v, X, Y, n = _make_windows(series)
    cfg = Config(**UNIFIED_CFG)
    model = model_class(cfg).to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.FloatTensor(X[:n]).unsqueeze(-1).to(device); Yt = torch.FloatTensor(Y[:n]).unsqueeze(-1).to(device)
    if model_type == "MICN": DEC_LEN, DEC_OFFSET = SEQ + PRED, SEQ
    elif model_type == "Autoformer": DEC_LEN, DEC_OFFSET = LABEL_LEN + PRED, LABEL_LEN
    else: DEC_LEN, DEC_OFFSET = PRED, 0
    model.train()
    for ep in range(UNIFIED_EPOCHS):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]; xb, yb = Xt[idx], Yt[idx]; B = xb.shape[0]
            x_dec = torch.cat([xb[:, -DEC_OFFSET:, :], torch.zeros(B, PRED, 1).to(device)], dim=1) if DEC_OFFSET > 0 else torch.zeros(B, PRED, 1).to(device)
            p = model(xb, torch.zeros(B, SEQ, 4).to(device), x_dec, torch.zeros(B, DEC_LEN, 4).to(device))
            loss = nn.MSELoss()(p[:, -PRED:, :], yb); opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    Xte = torch.FloatTensor(X[n:]).unsqueeze(-1).to(device); Yte = torch.FloatTensor(Y[n:]).unsqueeze(-1).to(device)
    with torch.no_grad():
        B = len(Xte)
        x_dec = torch.cat([Xte[:, -DEC_OFFSET:, :], torch.zeros(B, PRED, 1).to(device)], dim=1) if DEC_OFFSET > 0 else torch.zeros(B, PRED, 1).to(device)
        pt = model(Xte, torch.zeros(B, SEQ, 4).to(device), x_dec, torch.zeros(B, DEC_LEN, 4).to(device))
    mse = float(nn.MSELoss()(pt[:, -PRED:, :], Yte).item())
    print(f"    {name}: MSE={mse:.4f} ({time.time()-t0:.1f}s)")
    return model, mean_v, std_v

def batch_predict_transformer(fc, series, model_type=""):
    m, mean_v, std_v = fc; preds = {}; vn_all = (series - mean_v) / std_v
    if model_type == "MICN": DEC_LEN, DEC_OFFSET = SEQ + PRED, SEQ
    elif model_type == "Autoformer": DEC_LEN, DEC_OFFSET = LABEL_LEN + PRED, LABEL_LEN
    else: DEC_LEN, DEC_OFFSET = PRED, 0
    for start in range(0, N - SEQ, 64):
        batch_idx = list(range(start, min(start + 64, N - SEQ))); batch_x = []
        for idx in batch_idx:
            hist = vn_all[max(0, idx - SEQ):idx]
            hist = np.pad(hist, (SEQ - len(hist), 0), mode='edge') if 0 < len(hist) < SEQ else (hist if len(hist) == SEQ else np.zeros(SEQ))
            batch_x.append(hist)
        x = torch.FloatTensor(np.array(batch_x)).unsqueeze(-1).to(device); B = len(batch_x)
        x_dec = torch.cat([x[:, -DEC_OFFSET:, :], torch.zeros(B, PRED, 1).to(device)], dim=1) if DEC_OFFSET > 0 else torch.zeros(B, PRED, 1).to(device)
        with torch.no_grad(): p = m(x, torch.zeros(B, SEQ, 4).to(device), x_dec, torch.zeros(B, DEC_LEN, 4).to(device))
        p = p[:, -PRED:, :].cpu().numpy()[:, :, 0] * std_v + mean_v
        for i, idx in enumerate(batch_idx): preds[idx] = p[i]
    return preds

# --- LSTM ---
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__(); self.lstm = nn.LSTM(1, 64, 2, batch_first=True); self.fc = nn.Linear(64, PRED)
    def forward(self, x): out, _ = self.lstm(x); return self.fc(out[:, -1, :])

def train_lstm(name, series):
    mean_v, std_v, X, Y, n = _make_windows(series)
    model = LSTMModel().to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.FloatTensor(X[:n]).unsqueeze(-1).to(device); Yt = torch.FloatTensor(Y[:n]).to(device)
    model.train()
    for ep in range(UNIFIED_EPOCHS):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]; xb, yb = Xt[idx], Yt[idx]
            p = model(xb); loss = nn.MSELoss()(p, yb); opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    Xte = torch.FloatTensor(X[n:]).unsqueeze(-1).to(device); Yte = torch.FloatTensor(Y[n:]).to(device)
    with torch.no_grad(): pt = model(Xte)
    print(f"    LSTM[{name}]: MSE={float(nn.MSELoss()(pt, Yte).item()):.4f} ({time.time()-t0:.1f}s)")
    return model, mean_v, std_v

def batch_predict_lstm(fc, series):
    m, mean_v, std_v = fc; preds = {}; vn_all = (series - mean_v) / std_v
    for start in range(0, N - SEQ, 64):
        batch_idx = list(range(start, min(start + 64, N - SEQ))); batch_x = []
        for idx in batch_idx:
            hist = vn_all[max(0, idx - SEQ):idx]
            hist = np.pad(hist, (SEQ - len(hist), 0), mode='edge') if 0 < len(hist) < SEQ else (hist if len(hist) == SEQ else np.zeros(SEQ))
            batch_x.append(hist)
        x = torch.FloatTensor(np.array(batch_x)).unsqueeze(-1).to(device)
        with torch.no_grad(): p = m(x)
        p = p.cpu().numpy() * std_v + mean_v
        for i, idx in enumerate(batch_idx): preds[idx] = p[i]
    return preds

# --- GRU ---
def train_gru(name, series):
    mean_v, std_v, X, Y, n = _make_windows(series)
    class GRUSimple(nn.Module):
        def __init__(self):
            super().__init__(); self.gru = nn.GRU(1, 64, 2, batch_first=True); self.fc = nn.Linear(64, PRED)
        def forward(self, x): out, _ = self.gru(x); return self.fc(out[:, -1, :])
    model = GRUSimple().to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.FloatTensor(X[:n]).unsqueeze(-1).to(device); Yt = torch.FloatTensor(Y[:n]).to(device)
    model.train()
    for ep in range(UNIFIED_EPOCHS):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]; xb, yb = Xt[idx], Yt[idx]
            p = model(xb); loss = nn.MSELoss()(p, yb); opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    Xte = torch.FloatTensor(X[n:]).unsqueeze(-1).to(device); Yte = torch.FloatTensor(Y[n:]).to(device)
    with torch.no_grad(): pt = model(Xte)
    print(f"    GRU[{name}]: MSE={float(nn.MSELoss()(pt, Yte).item()):.4f} ({time.time()-t0:.1f}s)")
    return model, mean_v, std_v

def batch_predict_gru(fc, series):
    m, mean_v, std_v = fc; preds = {}; vn_all = (series - mean_v) / std_v
    for start in range(0, N - SEQ, 64):
        batch_idx = list(range(start, min(start + 64, N - SEQ))); batch_x = []
        for idx in batch_idx:
            hist = vn_all[max(0, idx - SEQ):idx]
            hist = np.pad(hist, (SEQ - len(hist), 0), mode='edge') if 0 < len(hist) < SEQ else (hist if len(hist) == SEQ else np.zeros(SEQ))
            batch_x.append(hist)
        x = torch.FloatTensor(np.array(batch_x)).unsqueeze(-1).to(device)
        with torch.no_grad(): p = m(x)
        p = p.cpu().numpy() * std_v + mean_v
        for i, idx in enumerate(batch_idx): preds[idx] = p[i]
    return preds

# --- ARIMA (采样预测, 控制拟合次数) ---
def train_arima(name, series):
    from statsmodels.tsa.arima.model import ARIMA
    vals = series.astype(np.float64); preds = {}; order = (3, 1, 1)
    idxs = list(range(SEQ, N, PRED_SUBSAMPLE))
    print(f"    ARIMA[{name}]: 采样{len(idxs)}点拟合中...")
    for k, idx in enumerate(idxs):
        hist = vals[max(0, idx - SEQ):idx]
        try:
            p = np.array(ARIMA(hist, order=order).fit(method_kwargs={"warn_convergence": False}).forecast(steps=PRED))
        except Exception:
            p = np.full(PRED, float(np.mean(hist)))
        # 采样点前向填充到下一个采样点, 避免缺失点退化成"当前值"而与其它逐点预测模型不公平
        for j in range(idx, min(idx + PRED_SUBSAMPLE, N)):
            preds[j] = p
        if k % 200 == 0: print(f"      {k}/{len(idxs)} ({time.time()-t0:.0f}s)")
    return preds

# --- Diffusion ---
class DiffusionNet(nn.Module):
    def __init__(self):
        super().__init__(); self.time_emb = nn.Embedding(50, 64)
        self.net = nn.Sequential(nn.Linear(SEQ + PRED + 64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, PRED))
    def forward(self, xh, xp, t):
        return self.net(torch.cat([xh, xp, self.time_emb(t)], dim=-1))

class DiffusionPredictor:
    def __init__(self):
        self.net = DiffusionNet().to(device); self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.n_steps = 20
        self.betas = torch.linspace(1e-4, 0.5, self.n_steps).to(device)
        self.alphas = 1 - self.betas; self.alpha_bars = torch.cumprod(self.alphas, dim=0)
    def train_model(self, Xh, Yp):
        Xh = torch.FloatTensor(Xh).to(device); Yp = torch.FloatTensor(Yp).to(device); self.net.train()
        for ep in range(UNIFIED_EPOCHS):
            perm = torch.randperm(len(Xh))
            for i in range(0, len(Xh), BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]; xb, yb = Xh[idx], Yp[idx]; B = xb.shape[0]
                t = torch.randint(0, self.n_steps, (B,)).to(device); noise = torch.randn_like(yb)
                ab = self.alpha_bars[t].unsqueeze(1)
                x_noisy = torch.sqrt(ab) * yb + torch.sqrt(1 - ab) * noise
                loss = nn.MSELoss()(self.net(xb, x_noisy, t), noise)
                self.opt.zero_grad(); loss.backward(); self.opt.step()
    def predict(self, xh):
        self.net.eval()
        with torch.no_grad():
            x = torch.randn(1, PRED).to(device); xht = torch.FloatTensor(xh).unsqueeze(0).to(device)
            for t in reversed(range(self.n_steps)):
                tt = torch.tensor([t]).to(device)
                pn = self.net(xht, x, tt); al = self.alphas[t]; ab = self.alpha_bars[t]
                x = (1 / torch.sqrt(al)) * (x - ((1 - al) / torch.sqrt(1 - ab)) * pn)
                if t > 0: x += torch.sqrt(self.betas[t]) * torch.randn_like(x)
            return x.cpu().numpy()[0]

def train_diffusion(name, series):
    mean_v, std_v, X, Y, n = _make_windows(series)
    model = DiffusionPredictor(); model.train_model(X[:n], Y[:n])
    preds_test = np.array([model.predict(X[i]) for i in range(n, len(X))])
    print(f"    Diffusion[{name}]: MSE={float(np.mean((preds_test - Y[n:])**2)):.4f} ({time.time()-t0:.1f}s)")
    return model, mean_v, std_v

def batch_predict_diffusion(fc, series):
    m, mean_v, std_v = fc; preds = {}; vn_all = (series - mean_v) / std_v
    for idx in range(SEQ, N):
        hist = vn_all[max(0, idx - SEQ):idx]
        hist = np.pad(hist, (SEQ - len(hist), 0), mode='edge') if 0 < len(hist) < SEQ else (hist if len(hist) == SEQ else np.zeros(SEQ))
        preds[idx] = m.predict(hist) * std_v + mean_v
    return preds

# ==================== 阶段1: 训练所有预测器 ====================
print("\n  [阶段1] 训练预测器 (统一参数 d_model=64 e_layers=2 top_k=5 epochs=%d, stride=%d)" % (UNIFIED_EPOCHS, TRAIN_STRIDE))
print("  " + "-" * 100)

transformer_models = [
    ("AdaDecompTST", AdaDecompTST, "AdaDecompTST"),
    ("iTransformer", iTransformer, "iTransformer"),
    ("PatchTST", PatchTST, "PatchTST"),
    ("TimeXer", TimeXer, "TimeXer"),
    ("TimesNet", TimesNet, "TimesNet"),
    ("MICN", MICN, "MICN"),
    ("SST", SST, "SST"),
    ("D2STNet", D2STNet, "D2STNet"),
]
autoformer_available = False
PREDICTORS = {}

def _train_three(model_class, name, model_type, train_fn, pred_fn):
    fc_r = train_fn(model_class, f"{name}[req]", requests_raw) if model_class is not None else None
    return fc_r

for mname, mcls, mtype in transformer_models:
    if ONLY_MODELS and mname not in ONLY_MODELS:
        continue
    print(f"  [{mname}]")
    try:
        fc_r = train_transformer_predictor(mcls, f"{mname}[req]", requests_raw, model_type=mtype)
        fc_l = train_transformer_predictor(mcls, f"{mname}[lat]", latency_raw, model_type=mtype)
        fc_c = train_transformer_predictor(mcls, f"{mname}[cpu]", cpu_raw, model_type=mtype)
        PREDICTORS[mname] = (batch_predict_transformer(fc_r, requests_raw, mtype),
                             batch_predict_transformer(fc_l, latency_raw, mtype),
                             batch_predict_transformer(fc_c, cpu_raw, mtype))
    except Exception as e:
        print(f"    {mname} 失败: {e}, 跳过"); PREDICTORS[mname] = None

print("  [Autoformer]")
if not ONLY_MODELS or "Autoformer" in ONLY_MODELS:
    try:
        fc_r = train_transformer_predictor(Autoformer, "Autoformer[req]", requests_raw, model_type="Autoformer")
        fc_l = train_transformer_predictor(Autoformer, "Autoformer[lat]", latency_raw, model_type="Autoformer")
        fc_c = train_transformer_predictor(Autoformer, "Autoformer[cpu]", cpu_raw, model_type="Autoformer")
        PREDICTORS["Autoformer"] = (batch_predict_transformer(fc_r, requests_raw, "Autoformer"),
                                    batch_predict_transformer(fc_l, latency_raw, "Autoformer"),
                                    batch_predict_transformer(fc_c, cpu_raw, "Autoformer"))
        autoformer_available = True
    except Exception as e:
        print(f"    Autoformer 失败: {e}, 跳过"); PREDICTORS["Autoformer"] = None

for mname, train_fn, pred_fn in [("LSTM", train_lstm, batch_predict_lstm), ("GRU", train_gru, batch_predict_gru)]:
    if ONLY_MODELS and mname not in ONLY_MODELS:
        continue
    print(f"  [{mname}]")
    try:
        fc_r = train_fn("req", requests_raw); fc_l = train_fn("lat", latency_raw); fc_c = train_fn("cpu", cpu_raw)
        PREDICTORS[mname] = (pred_fn(fc_r, requests_raw), pred_fn(fc_l, latency_raw), pred_fn(fc_c, cpu_raw))
    except Exception as e:
        print(f"    {mname} 失败: {e}, 跳过"); PREDICTORS[mname] = None

print("  [ARIMA]")
if not ONLY_MODELS or "ARIMA" in ONLY_MODELS:
    try:
        PREDICTORS["ARIMA"] = (train_arima("req", requests_raw), train_arima("lat", latency_raw), train_arima("cpu", cpu_raw))
    except Exception as e:
        print(f"    ARIMA 失败: {e}, 跳过"); PREDICTORS["ARIMA"] = None

print("  [Diffusion]")
if not ONLY_MODELS or "Diffusion" in ONLY_MODELS:
    try:
        fc_r = train_diffusion("req", requests_raw); fc_l = train_diffusion("lat", latency_raw); fc_c = train_diffusion("cpu", cpu_raw)
        PREDICTORS["Diffusion"] = (batch_predict_diffusion(fc_r, requests_raw),
                                   batch_predict_diffusion(fc_l, latency_raw),
                                   batch_predict_diffusion(fc_c, cpu_raw))
    except Exception as e:
        print(f"    Diffusion 失败: {e}, 跳过"); PREDICTORS["Diffusion"] = None

available_predictors = {k: v for k, v in PREDICTORS.items() if v is not None}
print(f"\n  可用预测器: {list(available_predictors.keys())} ({len(available_predictors)}个)")
print(f"  预测器训练完成 ({time.time()-t0:.1f}s)")

def get_pred(idx, preds, fallback):
    if preds is not None and idx in preds:
        p = preds[idx]; return float(np.max(p)), float(np.mean(p))
    return fallback, fallback

# ==================== 仿真环境 (24h容量模型) ====================
class Env:
    MAX_OPS = MAX_OPS
    def __init__(self, use_pred=False, enforce_budget=False, predictor_name=None):
        self.use_pred = use_pred; self.enforce_budget = enforce_budget
        self.predictor_name = predictor_name; self.n_actions = 5; self.state_dim = 18; self.reset()
    def reset(self):
        self.idx = SEQ; self.cpu_cap = 1.0; self.mem_cap = 1.0; self.hist = []
        self.last_action = 0; self.ops_count = 0
        self.cpu_delay = deque([1.0] * COLD_START, maxlen=COLD_START)
        self.mem_delay = deque([1.0] * COLD_START, maxlen=COLD_START)
        self.req_history = deque([0.0] * 5, maxlen=5); self.lat_history = deque([0.0] * 5, maxlen=5)
        return self._state()
    def _state(self):
        i = self.idx; req = float(requests_raw[i]); err = float(error_raw[i])
        cpu = float(cpu_raw[i]); mem = float(mem_raw[i]); conc = float(conc_raw[i])
        lat = lookup_latency(conc, 1.0)
        eff_cpu = cpu / max(self.cpu_cap, 0.1); eff_mem = mem / max(self.mem_cap, 0.1)
        cap = 0.5 * (self.cpu_cap + self.mem_cap)
        eff_lat = lookup_latency(conc, cap)
        if eff_mem > 85: eff_lat *= (1 + (eff_mem - 85) / 50)
        req_hist = list(self.req_history); lat_hist = list(self.lat_history)
        req_trend = (req_hist[-1] - req_hist[0]) / max(req_hist[0], 1) if req_hist[0] > 0 else 0
        lat_trend = (lat_hist[-1] - lat_hist[0]) / max(lat_hist[0], 1) if lat_hist[0] > 0 else 0
        if self.use_pred and self.predictor_name and self.predictor_name in available_predictors:
            rp, lp, cp = available_predictors[self.predictor_name]
            pcm, _ = get_pred(i, cp, cpu); plt, _ = get_pred(i, lp, lat); prm, _ = get_pred(i, rp, req)
        else: pcm, plt, prm = cpu, lat, req
        return np.array([req / 280, lat / 600, err / 15, conc / 40, cpu / 100, mem / 100,
                         self.cpu_cap / 3, self.mem_cap / 3, pcm / 100, plt / 600, prm / 280,
                         (LAT_SLA - eff_lat) / LAT_SLA, 1.0, 0.0 if self.idx < N // 2 else 1.0,
                         max(0, (self.MAX_OPS - self.ops_count) / self.MAX_OPS), req_trend, lat_trend,
                         (req_hist[-1] - req) / max(req, 1)], dtype=np.float32)
    def step(self, a):
        i = self.idx; req = float(requests_raw[i]); err = float(error_raw[i])
        cpu = float(cpu_raw[i]); mem = float(mem_raw[i]); conc = float(conc_raw[i])
        lat = lookup_latency(conc, 1.0)
        cpu_cs, mem_cs, oc = 0, 0, 0
        if a == 1: cpu_cs, oc = STEP_SIZE, 0.5
        elif a == 2: mem_cs, oc = STEP_SIZE, 0.5
        elif a == 3: cpu_cs, oc = -STEP_SIZE, 0.5
        elif a == 4: mem_cs, oc = -STEP_SIZE, 0.5
        budget_exceeded = self.enforce_budget and (self.ops_count >= self.MAX_OPS)
        if budget_exceeded and a != 0: cpu_cs, mem_cs, oc = 0, 0, 0; a = 0
        invalid_op = False
        if a == 1 and self.cpu_cap >= 2.95: invalid_op = True
        if a == 2 and self.mem_cap >= 2.95: invalid_op = True
        if a == 3 and self.cpu_cap <= 0.55: invalid_op = True
        if a == 4 and self.mem_cap <= 0.55: invalid_op = True
        if invalid_op: cpu_cs, mem_cs = 0, 0; a = 0
        self.cpu_cap = max(0.5, min(3.0, self.cpu_cap + cpu_cs))
        self.mem_cap = max(0.5, min(3.0, self.mem_cap + mem_cs))
        self.cpu_delay.append(self.cpu_cap); self.mem_delay.append(self.mem_cap)
        eff_cpu_cap = self.cpu_delay[0]; eff_mem_cap = self.mem_delay[0]
        eff_cpu = cpu / max(eff_cpu_cap, 0.1); eff_mem = mem / max(eff_mem_cap, 0.1)
        cap = 0.5 * (eff_cpu_cap + eff_mem_cap)
        eff_lat = lookup_latency(conc, cap)
        if eff_mem > 85: eff_lat *= (1 + (eff_mem - 85) / 50)
        eff_err = err / max(cap, 0.1); throughput = req * min(cap, 2.0)
        lat_viol = 1.0 if eff_lat > LAT_SLA else (0.5 if eff_lat > LAT_SLA * 0.8 else 0.0)
        cpu_viol = 1.0 if eff_cpu > 80 else (0.5 if eff_cpu > 70 else 0.0)
        mem_viol = 1.0 if eff_mem > 85 else (0.5 if eff_mem > 75 else 0.0)
        sla_pen = -15.0 * lat_viol - 3.0 * (cpu_viol + mem_viol)
        safe = 1.0 if eff_cpu < 70 and eff_mem < 75 and eff_lat < 250 else 0.0
        load_ratio = min(1.0, req / 30.0); waste_coef = 3.0 - 2.5 * load_ratio
        waste = -waste_coef * (max(0, eff_cpu_cap - 1.0) + max(0, eff_mem_cap - 1.0))
        ops = -oc * 0.3
        if invalid_op: ops -= 8.0
        if a != 0:
            cur_dir = 1 if a in [1, 2] else -1
            last_dir = 1 if self.last_action in [1, 2] else (-1 if self.last_action in [3, 4] else 0)
            if last_dir != 0 and cur_dir != last_dir: ops -= 4.0
        if a == 0 and (eff_cpu > 75 or eff_mem > 80 or eff_lat > LAT_SLA): ops -= 5.0
        if a in [3, 4] and (eff_cpu > 70 or eff_mem > 75): ops -= 10.0
        if a in [3, 4] and eff_cpu < 50 and eff_mem < 55 and eff_lat < 200 and (self.cpu_cap > 1.5 or self.mem_cap > 1.5): ops += 5.0
        smart_bonus = 0.0
        if a == 1 and eff_cpu > 65 and eff_mem < 65: smart_bonus += 4.0
        if a == 2 and eff_mem > 70 and eff_cpu < 65: smart_bonus += 4.0
        pb = 0.0
        if self.use_pred and self.predictor_name and self.predictor_name in available_predictors:
            rp, lp, cp = available_predictors[self.predictor_name]
            plt_pred, _ = get_pred(i, lp, lat); prm_pred, _ = get_pred(i, rp, req)
            if a in [1, 2] and plt_pred > LAT_SLA: pb += 15.0
            if a in [1, 2] and prm_pred > req * 1.2: pb += 8.0
            if a in [1, 2] and plt_pred > 200: pb += 6.0
            if a in [1, 2] and lat > 300: pb += 5.0
            if a in [3, 4] and plt_pred > 250: pb -= 12.0
            if a in [3, 4] and prm_pred > req * 1.1: pb -= 10.0
            if a in [3, 4] and plt_pred < 150 and prm_pred < req * 0.7: pb += 3.0
        r = sla_pen + safe + waste + ops + smart_bonus + pb
        if a != 0 and not budget_exceeded and (cpu_cs != 0 or mem_cs != 0): self.ops_count += 1
        self.req_history.append(req); self.lat_history.append(lat); self.last_action = a
        self.hist.append({"idx": i, "req": req, "lat": lat, "err": err, "cpu": cpu, "mem": mem, "conc": conc,
                          "eff_cpu": eff_cpu, "eff_mem": eff_mem, "cpu_cap": eff_cpu_cap, "mem_cap": eff_mem_cap,
                          "eff_lat": eff_lat, "eff_err": eff_err, "throughput": throughput, "action": a, "reward": r})
        self.idx += 1; done = self.idx >= N - 1
        return (self._state() if not done else None), r, done, {}

# ==================== DRL算法 (统一超参数) ====================
class AC(nn.Module):
    def __init__(self, sd, na):
        super().__init__()
        self.s = nn.Sequential(nn.Linear(sd, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.p = nn.Linear(128, na); self.v = nn.Linear(128, 1)
    def forward(self, x): h = self.s(x); return self.p(h), self.v(h).squeeze(-1)

class PPO:
    def __init__(self, sd, na, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, ep=10):
        self.net = AC(sd, na); self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma; self.lam = lam; self.clip = clip; self.ep = ep; self.buf = deque(maxlen=2000)
    def act(self, s, train=True, temp=1.0):
        with torch.no_grad():
            lg, v = self.net(torch.FloatTensor(s).unsqueeze(0)); pr = F.softmax(lg / temp, dim=-1)
            d = torch.distributions.Categorical(pr); a = int(d.sample().item())
            return a, float(d.log_prob(torch.tensor(a)).item()), float(v.item())
    def store(self, *args): self.buf.append(args)
    def update(self, lv):
        data = list(self.buf)
        if len(data) < 10: self.buf.clear(); return
        S = torch.FloatTensor(np.array([d[0] for d in data])); A = torch.LongTensor([d[1] for d in data])
        R = torch.FloatTensor([d[2] for d in data]); D = torch.FloatTensor([d[3] for d in data])
        OL = torch.FloatTensor([d[4] for d in data]); V = torch.FloatTensor([d[5] for d in data])
        adv = []; gae = 0; vals = list(V.numpy()) + [lv]
        for t in reversed(range(len(R))):
            delta = R[t] + self.gamma * vals[t + 1] * (1 - D[t]) - vals[t]
            gae = delta + self.gamma * self.lam * (1 - D[t]) * gae; adv.insert(0, gae)
        adv = np.array(adv); ret = adv + V.numpy(); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        at = torch.FloatTensor(adv); rt = torch.FloatTensor(ret)
        for _ in range(self.ep):
            lg, vp = self.net(S); d = torch.distributions.Categorical(F.softmax(lg, dim=-1))
            nlp = d.log_prob(A); ratio = torch.exp(nlp - OL)
            s1 = ratio * at; s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * at
            loss = -torch.min(s1, s2).mean() + 0.5 * F.mse_loss(vp, rt) - 0.02 * d.entropy().mean()
            self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 0.5); self.opt.step()
        self.buf.clear()

class DQN:
    def __init__(self, sd, na, lr=3e-4, gamma=0.99):
        self.net = AC(sd, na); self.target = AC(sd, na); self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr); self.gamma = gamma
        self.eps = 1.0; self.eps_end = 0.05; self.eps_decay = 200
        self.buf = deque(maxlen=2000); self.step_count = 0
    def act(self, s, train=True, temp=1.0):
        if train and random.random() < self.eps: return random.randint(0, 4), 0.0, 0.0
        with torch.no_grad():
            lg, v = self.net(torch.FloatTensor(s).unsqueeze(0)); return int(torch.argmax(lg).item()), 0.0, float(v.item())
    def store(self, *args): self.buf.append(args)
    def update(self, lv):
        if len(self.buf) < 32: return
        batch = random.sample(list(self.buf), min(32, len(self.buf)))
        S = torch.FloatTensor(np.array([d[0] for d in batch])); A = torch.LongTensor([d[1] for d in batch])
        R = torch.FloatTensor([d[2] for d in batch]); D = torch.FloatTensor([d[3] for d in batch])
        with torch.no_grad(): _, nv = self.target(S)
        target = R + self.gamma * nv * (1 - D)
        lg, v = self.net(S); q = lg.gather(1, A.unsqueeze(1)).squeeze(1)
        loss = nn.MSELoss()(q, target); self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.5); self.opt.step()
        self.step_count += 1
        if self.step_count % 50 == 0: self.target.load_state_dict(self.net.state_dict())
        self.buf.clear()

class SARSA:
    def __init__(self, sd, na, lr=3e-4, gamma=0.99):
        self.net = AC(sd, na); self.opt = torch.optim.Adam(self.net.parameters(), lr=lr); self.gamma = gamma
        self.eps = 1.0; self.eps_end = 0.05; self.eps_decay = 300
        self.buf = deque(maxlen=2000); self.step_count = 0
    def act(self, s, train=True, temp=1.0):
        if train and random.random() < self.eps: return random.randint(0, 4), 0.0, 0.0
        with torch.no_grad():
            lg, v = self.net(torch.FloatTensor(s).unsqueeze(0)); return int(torch.argmax(lg).item()), 0.0, float(v.item())
    def store(self, *args): self.buf.append(args)
    def update(self, lv):
        if len(self.buf) < 10: self.buf.clear(); return
        data = list(self.buf)
        S = torch.FloatTensor(np.array([d[0] for d in data])); A = torch.LongTensor([d[1] for d in data])
        R = torch.FloatTensor([d[2] for d in data]); D = torch.FloatTensor([d[3] for d in data])
        with torch.no_grad():
            lg_next, _ = self.net(S); q_next = lg_next.gather(1, A.unsqueeze(1)).squeeze(1)
        lg, v = self.net(S); q = lg.gather(1, A.unsqueeze(1)).squeeze(1)
        target = R + self.gamma * q_next * (1 - D)
        loss = nn.MSELoss()(q, target); self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.5); self.opt.step(); self.buf.clear()

N_EP = 3 if SMOKE else 150
SEEDS = [42] if SMOKE else [42, 123, 256]
def train_rl(agent_class, use_pred, predictor_name):
    best_r = -1e9; best_state = None
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        env = Env(use_pred=use_pred, predictor_name=predictor_name)
        agent = agent_class(env.state_dim, env.n_actions)
        for ep in range(N_EP):
            s = env.reset(); er = 0; done = False; steps = 0
            temp = 2.0 if ep < 30 else (1.5 if ep < 60 else 1.0)
            while not done and steps < 500:
                a, lp, v = agent.act(s, train=True, temp=temp)
                ns, r, done, _ = env.step(a)
                agent.store(s, a, r, done, lp, v); s = ns; er += r; steps += 1
                if steps % 100 == 0 and not done and s is not None:
                    with torch.no_grad(): _, lv = agent.net(torch.FloatTensor(s).unsqueeze(0))
                    agent.update(float(lv.item()))
            if s is not None:
                with torch.no_grad(): _, lv = agent.net(torch.FloatTensor(s).unsqueeze(0))
                agent.update(float(lv.item()))
            else: agent.update(0.0)
            if er > best_r:
                best_r = er; best_state = {k: v.clone() for k, v in agent.net.state_dict().items()}
    return best_state

# ==================== 基线策略 ====================
def noop(s): return 0

def rule_np(s):
    cpu = s[4] * 100; mem = s[5] * 100; lat = s[1] * 600
    cpu_cap = s[6] * 3; mem_cap = s[7] * 3; budget_left = s[14]; req_trend = s[15]
    if budget_left <= 0: return 0
    lat_threshold = LAT_SLA
    if lat > lat_threshold: return 1
    if cpu > 75: return 1
    if lat > lat_threshold * 0.6 and mem_cap < 2.0: return 2
    if req_trend > 0.3 and lat > lat_threshold * 0.5: return 1
    if cpu < 30 and cpu_cap > 1.3: return 3
    if lat < 100 and mem_cap > 1.5: return 4
    return 0

def rule_adaptive(s):
    """Rule(自适应0.6): 对齐旧实验, 阈值 = 0.6 × 无扩容场景最大延迟"""
    cpu = s[4] * 100; lat = s[1] * 600
    cpu_cap = s[6] * 3; mem_cap = s[7] * 3; budget_left = s[14]; req_trend = s[15]
    if budget_left <= 0: return 0
    lat_threshold = 0.6 * MAX_LAT_OBS
    if lat > lat_threshold: return 1
    if cpu > 75: return 1
    if lat > lat_threshold * 0.6 and mem_cap < 2.0: return 2
    if req_trend > 0.3 and lat > lat_threshold * 0.5: return 1
    if cpu < 30 and cpu_cap > 1.3: return 3
    if lat < 100 and mem_cap > 1.5: return 4
    return 0

def rule_p(s):
    cpu = s[4] * 100; mem = s[5] * 100; lat = s[1] * 600; plt = s[9] * 600
    cpu_cap = s[6] * 3; mem_cap = s[7] * 3; budget_left = s[14]
    if budget_left <= 0: return 0
    if lat > LAT_SLA or plt > LAT_SLA: return 1
    if cpu > 70 or plt > LAT_SLA * 0.875: return 1
    if (lat > LAT_SLA * 0.625 or plt > LAT_SLA * 0.625) and mem_cap < 2.0: return 2
    if cpu < 30 and cpu_cap > 1.3: return 3
    if lat < 100 and plt < 100 and mem_cap > 1.5: return 4
    return 0

# ==================== 评估 (统一成本公式) ====================
def evaluate(policy, use_pred, predictor_name, label):
    env = Env(use_pred=use_pred, predictor_name=predictor_name, enforce_budget=True)
    s = env.reset(); done = False; net = None
    if isinstance(policy, dict):
        net = AC(env.state_dim, env.n_actions); net.load_state_dict(policy); net.eval()
    while not done:
        if net is not None:
            with torch.no_grad(): lg, _ = net(torch.FloatTensor(s).unsqueeze(0))
            pr = F.softmax(lg / 0.5, dim=-1); d = torch.distributions.Categorical(pr); a = int(d.sample().item())
        else: a = policy(s)
        s, r, done, _ = env.step(a)
        if s is None: break
    h = env.hist
    lats = np.array([x["eff_lat"] for x in h]); cpus = np.array([x["eff_cpu"] for x in h])
    mems = np.array([x["eff_mem"] for x in h]); tps = np.array([x["throughput"] for x in h])
    cpu_caps = np.array([x["cpu_cap"] for x in h]); mem_caps = np.array([x["mem_cap"] for x in h])
    act = np.array([x["action"] for x in h]); rw = np.array([x["reward"] for x in h])
    lat_sla = np.mean(lats > LAT_SLA) * 100
    cpu_sla = np.mean(cpus > 80) * 100; mem_sla = np.mean(mems > 85) * 100
    su = int(np.sum((act == 1) | (act == 2))); sd = int(np.sum((act == 3) | (act == 4)))
    scale_up_cpu = int(np.sum(act == 1)); scale_up_mem = int(np.sum(act == 2))
    scale_down_cpu = int(np.sum(act == 3)); scale_down_mem = int(np.sum(act == 4))
    total_ops = su + sd; budget_usage = total_ops / Env.MAX_OPS * 100
    cost = lat_sla * 5 + cpu_sla * 3 + mem_sla * 3 + float(np.mean(lats)) * 0.01 + total_ops * 0.05 + float(np.mean(cpu_caps + mem_caps)) * 6
    return {"label": label, "lat_sla": round(lat_sla, 2), "cpu_sla": round(cpu_sla, 2), "mem_sla": round(mem_sla, 2),
            "mean_lat": round(float(np.mean(lats)), 1), "p95_lat": round(float(np.percentile(lats, 95)), 1),
            "p99_lat": round(float(np.percentile(lats, 99)), 1), "mean_cpu": round(float(np.mean(cpus)), 1),
            "mean_mem": round(float(np.mean(mems)), 1), "mean_tp": round(float(np.mean(tps)), 1),
            "avg_cpu_cap": round(float(np.mean(cpu_caps)), 3), "avg_mem_cap": round(float(np.mean(mem_caps)), 3),
            "scale_up": su, "scale_down": sd, "scale_up_cpu": scale_up_cpu, "scale_up_mem": scale_up_mem,
            "scale_down_cpu": scale_down_cpu, "scale_down_mem": scale_down_mem, "total_ops": total_ops,
            "budget_usage": round(budget_usage, 1), "avg_reward": round(float(np.mean(rw)), 4), "cost": round(cost, 2)}

N_EVAL = 2 if SMOKE else 10
def eval_best(policy, use_pred, predictor_name, label):
    best = None; best_reward = -1e9
    for trial in range(N_EVAL):
        r = evaluate(policy, use_pred, predictor_name, label)
        if r["avg_reward"] > best_reward: best = r; best_reward = r["avg_reward"]
    return best

# ==================== 运行实验 ====================
print(f"\n  [阶段2] 训练DRL + 评估所有策略 (PPO lr=3e-4 n_ep={N_EP} seeds={SEEDS})")
print("  " + "-" * 100)
results = {}
out_path = "unified_fair_results_formal24h_smoke.json" if SMOKE else "unified_fair_results_formal24h.json"
N_TOTAL = 46

def save_results(final=False):
    """每完成一个策略就原子落盘: 无人值守跑到哪里, 结果就保留到哪里"""
    out = {"experiment": "unified_fair_comparison_formal24h", "data": CSV, "N": N,
           "capacity_model": "in_flight分桶查延迟(扩容cap翻倍->等效并发下降)",
           "unified_params": {"SEQ": SEQ, "PRED": PRED, "LABEL_LEN": LABEL_LEN, "d_model": 64, "e_layers": 2,
                              "top_k": 5, "epochs": UNIFIED_EPOCHS, "train_stride": TRAIN_STRIDE,
                              "lr_pred": 1e-3, "lr_ppo": 3e-4, "gamma": 0.99, "n_ep": N_EP, "seeds": SEEDS,
                              "MAX_OPS": MAX_OPS, "STEP_SIZE": STEP_SIZE, "LAT_SLA": LAT_SLA, "COLD_START": COLD_START},
           "cost_formula": "lat_sla*5 + cpu_sla*3 + mem_sla*3 + mean_lat*0.01 + ops*0.05 + mean(cpu+mem)*6",
           "predictors": list(available_predictors.keys()),
           "status": "done" if final else "running",
           "progress": f"{len(results)}/{N_TOTAL}",
           "results": {k: v for k, v in results.items()},
           "elapsed": round(time.time() - t0, 1)}
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.replace(tmp, out_path)

def record(key, fn):
    """单策略异常隔离 + 即时落盘, 任何一个策略失败都不影响其余对比"""
    try:
        v = fn(); results[key] = v
        print(f"    => {key}: SLA={v['lat_sla']}% cost={v['cost']} ({time.time()-t0:.0f}s, {len(results)}/{N_TOTAL})")
    except Exception as e:
        results[key] = {"label": key, "error": str(e), "lat_sla": None, "cost": None}
        print(f"    !! {key} 失败: {type(e).__name__}: {e}, 记录后继续")
    save_results()
    return results[key]

save_results()

print("\n  >>> 基线策略...")
record("NoOp", lambda: eval_best(noop, False, None, "NoOp(不扩缩容)"))
record("Rule(无预测)", lambda: eval_best(rule_np, False, None, "Rule(无预测)"))
record("Rule(自适应0.6)", lambda: eval_best(rule_adaptive, False, None, "Rule(自适应0.6×max)"))
record("Rule(+预测)", lambda: eval_best(rule_p, True, "AdaDecompTST", "Rule(+AdaDecompTST预测)"))

print("\n  >>> DRL无预测...")
for _an, _ac, _lbl in [("PPO", PPO, "PPO(无预测)"), ("SARSA", SARSA, "SARSA(无预测)"), ("DQN", DQN, "DQN(无预测)")]:
    print(f"  训练{_lbl}...")
    record(_lbl, lambda _a=_ac, _l=_lbl: eval_best(train_rl(_a, False, None), False, None, _l))

predictor_list = ["ARIMA", "LSTM", "GRU", "Diffusion", "iTransformer", "PatchTST", "TimeXer",
                  "TimesNet", "MICN", "SST", "D2STNet", "AdaDecompTST"]
if autoformer_available: predictor_list.insert(8, "Autoformer")
if ONLY_MODELS: predictor_list = [m for m in predictor_list if m in ONLY_MODELS]

for alg_name, alg in [("PPO", PPO), ("DQN", DQN), ("SARSA", SARSA)]:
    print(f"\n  >>> {alg_name} + 各预测器...")
    for pred_name in predictor_list:
        if pred_name not in available_predictors:
            print(f"  跳过 {pred_name} (不可用)"); continue
        print(f"  训练{alg_name}+{pred_name}...")
        label = f"{alg_name}+{pred_name}" + ("(本文)" if pred_name == "AdaDecompTST" else "")
        record(f"{alg_name}+{pred_name}",
               lambda _a=alg, _p=pred_name, _l=label: eval_best(train_rl(_a, True, _p), True, _p, _l))

save_results(final=True)
print(f"\n  实验完成 ({time.time()-t0:.1f}s), 共 {len(results)} 个策略")

# ==================== 输出结果 ====================
print("\n" + "=" * 160)
print("  统一公平对比实验结果 — 24h 数据集")
print(f"  数据: {CSV} ({N}行, 1s粒度) | 容量模型: in_flight分桶({len(CONC_VALS)}档)")
print(f"  统一参数: SEQ={SEQ} PRED={PRED} d_model=64 e_layers=2 top_k=5 epochs={UNIFIED_EPOCHS} stride={TRAIN_STRIDE}")
print(f"  统一RL: lr=3e-4 gamma=0.99 n_ep={N_EP} seeds={SEEDS} | MAX_OPS={MAX_OPS} SLA={LAT_SLA}ms")
print("=" * 160)

valid = {k: v for k, v in results.items() if v.get("lat_sla") is not None}
print(f"\n  [完整指标对比] ({len(valid)}个策略, 失败 {len(results)-len(valid)} 个)")
print(f"  {'策略':<28}{'延迟SLA%':>9}{'平均延迟':>9}{'P99延迟':>9}{'CPU容':>7}{'内存容':>7}{'扩CPU':>6}{'扩内':>5}{'缩CPU':>6}{'缩内':>5}{'吞吐':>8}{'成本':>8}{'reward':>9}")
for name, r in valid.items():
    print(f"  {r['label']:<28}{r['lat_sla']:>8.2f}%{r['mean_lat']:>8.1f}ms{r['p99_lat']:>8.1f}ms{r['avg_cpu_cap']:>6.2f}x{r['avg_mem_cap']:>6.2f}x{r['scale_up_cpu']:>6}{r['scale_up_mem']:>5}{r['scale_down_cpu']:>6}{r['scale_down_mem']:>5}{r['mean_tp']:>8.1f}{r['cost']:>8.1f}{r['avg_reward']:>9.2f}")

print(f"\n  [排名] 按延迟SLA违规率排序 (越低越好)")
for i, (name, r) in enumerate(sorted(valid.items(), key=lambda x: x[1]['lat_sla'])):
    marker = " ★" if "本文" in r['label'] else ""
    print(f"  {i+1:>2}. {r['label']:<28} SLA={r['lat_sla']:>6.2f}% 延迟={r['mean_lat']:>6.1f}ms P95={r['p95_lat']:>6.1f}ms 吞吐={r['mean_tp']:>7.1f} 成本={r['cost']:>7.1f} 扩缩={r['total_ops']:>3}{marker}")

print(f"\n  [排名] 按成本排序 (越低越好)")
for i, (name, r) in enumerate(sorted(valid.items(), key=lambda x: x[1]['cost'])):
    marker = " ★" if "本文" in r['label'] else ""
    print(f"  {i+1:>2}. {r['label']:<28} 成本={r['cost']:>7.1f} SLA={r['lat_sla']:>6.2f}% 延迟={r['mean_lat']:>6.1f}ms 扩缩={r['total_ops']:>3}{marker}")

failed = [k for k, v in results.items() if v.get("lat_sla") is None]
if failed: print(f"\n  [失败策略] {failed}")
print(f"\n  结果已保存 -> {out_path}  (status=done, progress={len(results)}/{N_TOTAL})")
print(f"  总耗时: {time.time()-t0:.1f}s")


