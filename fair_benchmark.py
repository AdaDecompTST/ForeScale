# -*- coding: utf-8 -*-
"""统一规范对比实验: Rule / SimpleRule / MPC / DQN x 预测器, 在相同操作预算与执行条件下比较。

不修改内核文件, 不覆盖任何原有结果文件。

流程 (所有选择只用验证段 [0.6N, 0.7N) 的五项指标平均名次, 测试段只评估一次):
  数据划分 (按时间): 训练 [有效起点, 0.6N) / 验证 [0.6N, 0.7N) / 测试 [0.8N, N-PRED)
    (负载忙闲交替, 70-80% 为空闲段; 验证窗口必须包含高负载段才有区分度)
  执行条件 (所有控制器相同):
    * 操作预算 B (整个 24h 内最多 B 次扩缩容); 预算用完后普通操作被拦截,
      仅当已出现 SLA 违规 (CPU>80% / 内存>85% / 实际延迟>SLA) 时允许紧急扩容 (计入操作数)。
    * 缩容稳定窗口: 任意操作之后 9 个决策点内禁止缩容。
  控制器:
    * Rule(原)        : 内核 rule_p 的原始手写阈值 (预测延迟>300 / CPU>70 / 0.875 / 0.625 / 100 ...)
    * Rule(验证段调参): 在 Rule 的同一套逻辑上, 只用验证段从 12 组阈值中选一组
                        (延迟阈值系数 1.0/0.875/0.75 x CPU 70/80 x 是否加入实际延迟触发)
    * SimpleRule      : 阈值全部取自评分标准 (CPU 80% / 内存 85% / 延迟 300ms), 无可调系数
    * MPC             : mpc_decision_rank.py 的原实现, 放入相同预算环境
    * DQN             : 预算感知 DQN; 奖励权重 (LAM, MU) 与检查点都只用验证段选择
  评估: 每个策略从一天开始完整运行一次, 指标分别统计 全程 / 验证窗口 / 测试窗口。

用法 (按顺序):
  python fair_benchmark.py --rules  --shard 0 --nshard 6
  python fair_benchmark.py --mpc    --shard 0 --nshard 6
  python fair_benchmark.py --select --budget 100 --lam 2 --mu 4
  python fair_benchmark.py --choose
  python fair_benchmark.py --dqn    --shard 0 --nshard 22
  python fair_benchmark.py --merge
"""
import os, sys, json, time, functools, random, glob, csv
from collections import deque
os.environ['SMOKE'] = '0'; os.environ['MODELS'] = ''
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

t0 = time.time()
ARGV = sys.argv[1:]
MODE = next((a[2:] for a in ARGV if a in ('--rules', '--mpc', '--select', '--choose', '--dqn', '--merge', '--supplement', '--paper')), None)
def opt(name, default):
    return ARGV[ARGV.index(name) + 1] if name in ARGV else default
def sharded(items):
    k, m = int(opt('--shard', 0)), int(opt('--nshard', 1))
    only = opt('--only', None)
    if only == 'no_pred':
        items = [x for x in items if x[1] is None]
    elif only:
        items = [x for x in items if x[1] == only]
    return [x for i, x in enumerate(items) if i % m == k]

DEC, STAB, RHO = 30, 9, 1.0
BUDGETS = [int(x) for x in opt('--budgets', '100,300').split(',')]
LAMBDAS, MUS = [0.5, 2.0, 5.0], [1.0, 4.0, 10.0]
T_SLA, T_COST, T_P95 = 0.1, 0.5, 5.0        # 择优规则的"视为持平"阈值 (事先固定)
SEEDS = [int(x) for x in opt('--seeds', '42,123,256,7,2024').split(',')]
SEL_SEEDS = [42, 123]
TOTAL_STEPS = int(opt('--steps', 60000))
EP_LEN, CKPT_FRACS, EPS_END, EPS_FRAC = 500, (0.33, 0.58, 0.83, 1.0), 0.05, 0.6
CKPTS = sorted({max(1, int(round(fr * TOTAL_STEPS))) for fr in CKPT_FRACS})
METRICS = ['lat_sla', 'cpu_sla', 'mem_sla', 'mean_lat', 'p95_lat', 'mean_tp', 'avg_cpu_cap', 'avg_mem_cap',
           'scale_up', 'scale_down', 'total_ops', 'cost']
SEL_DIR, SELFILE = 'fair_sel', 'fair_selected.json'
# --v2: 奖励对齐 + 超参数调优一轮。奖励在原有基础上追加 W x (与成本公式同比例的每步成本);
# W / 学习率 / 折扣因子 只用验证段选择。
V2 = '--v2' in ARGV
W_LIST, LR_LIST, GAMMA_LIST = [0.0, 20.0, 60.0], [3e-4, 1e-3], [0.99, 0.995]
if V2: SEL_DIR, SELFILE = 'fair_sel_v2', 'fair_selected_v2.json'
SELFILE = opt('--selfile', SELFILE)          # 可指定另一份已选配置, 用于补充对照
HP = {'lr': 3e-4, 'gamma': 0.99}
OUT, TABLE, RANKTABLE = 'fair_benchmark_results.json', 'fair_benchmark_table.csv', 'fair_benchmark_rank.csv'

# ---------------- 内核 ----------------
MAIN = 'unified_fair_experiment_formal24h.py'
lines = open(MAIN, encoding='utf-8').read().split('\n')
i1 = next(i for i, l in enumerate(lines) if l.startswith('transformer_models = ['))
i2 = next(i for i, l in enumerate(lines) if l.startswith('def get_pred('))
i3 = next(i for i, l in enumerate(lines) if l.strip() == 'results = {}')
body = '\n'.join([l for l in lines[:i1] if '阶段1' not in l] + ['PREDICTORS = {}', 'available_predictors = {}',
                 'autoformer_available = False'] + lines[i2:i3])
for old, new in [('COLD_START = 10', 'COLD_START = 2'), ('MAX_OPS = 80', 'MAX_OPS = 1440'),
                 ('total_ops * 0.05', 'total_ops * 0.05 * (3227.0 / N)'),
                 ('self.idx += 1; done = self.idx >= N - 1', 'self.idx += DEC; done = self.idx >= N - 1')]:
    assert body.count(old) == 1, '内核已变化: ' + old
    body = body.replace(old, new)
g = {'__name__': '__fair_bench__', '__file__': os.path.abspath(MAIN), 'DEC': DEC}
exec(compile(body, MAIN + ':fair_bench', 'exec'), g)
torch.set_num_threads(1); torch.set_num_interop_threads(1)
N, SEQ, PRED, SLA = g['N'], g['SEQ'], g['PRED'], g['LAT_SLA']

def grid(i): return SEQ + ((i - SEQ) // DEC) * DEC
VALID_START = int(np.argmax(g['requests_raw'] > 0)) + SEQ
# 该数据集的负载是忙闲交替的 (高负载段约在 10-20%, 30-40%, 60-70%, 80-90% 时段)。验证窗口必须同时覆盖
# 低负载段和高负载段: 只用高负载段 (60-70%) 发现不了"低负载时把 CPU 容量压得过低"这类问题;
# 70-80% 是空闲段, 没有区分度。因此验证窗口取 50-70% (一段低负载 + 一段高负载), 训练截止到 50%。
TRAIN_LO, TRAIN_HI = grid(VALID_START), grid(int(N * 0.5))
FULL_W = (SEQ, N); VAL_W = (grid(int(N * 0.5)), grid(int(N * 0.7))); TEST_W = (grid(int(N * 0.8)), grid(N - PRED))

ENV_SRC = '''
class EnvB(Env):
    MAX_OPS = 1440
    LAM = 0.0; MU = 0.0
    W = 0.0                           # 奖励对齐权重: 每步追加 -W * 成本公式同比例代价 / 100
    def __init__(self, **kw):
        kw.pop('enforce_budget', None)
        super().__init__(enforce_budget=True, **kw)
        self.state_dim = 21           # 18 个内核观测量 + 距上次操作时间 + 能否缩容 + 操作进度
    def reset(self):
        self.since_op = 10 ** 6; self.last_real = 0
        super().reset()
        return self._state()
    def start(self, i0):
        self.reset(); self.idx = i0
        f = (i0 - SEQ) / float(N - SEQ)
        self.ops_count = int(max(0, min(EnvB.MAX_OPS, round(EnvB.MAX_OPS * f * random.uniform(0.5, 1.5)))))
        return self._state()
    def _state(self):
        f = max((self.idx - SEQ) / float(N - SEQ), 1e-6)
        pace = self.ops_count / max(1.0, EnvB.MAX_OPS * f)
        return np.append(super()._state(),
                         [min(self.since_op, 2 * STAB) / (2.0 * STAB),
                          1.0 if self.since_op >= STAB else 0.0,
                          min(pace, 2.0) / 2.0]).astype(np.float32)
    def step(self, a):
        if a in (3, 4) and self.since_op < STAB: a = 0            # 稳定窗口内禁止缩容
        if a == 3 and self.cpu_cap <= 1.0 + 1e-6: a = 0           # 缩容下限: 容量不低于基线 1.0 (所有控制器相同)
        if a == 4 and self.mem_cap <= 1.0 + 1e-6: a = 0
        blocked = 0.0
        if a != 0 and self.ops_count >= EnvB.MAX_OPS:
            i = self.idx
            eff_cpu = cpu_raw[i] / max(self.cpu_cap, 0.1); eff_mem = mem_raw[i] / max(self.mem_cap, 0.1)
            eff_lat = lookup_latency(conc_raw[i], 0.5 * (self.cpu_cap + self.mem_cap))
            if eff_mem > 85: eff_lat *= (1 + (eff_mem - 85) / 50)
            if a in (1, 2) and (eff_cpu > 80 or eff_mem > 85 or eff_lat > LAT_SLA):
                self.enforce_budget = False                        # 紧急扩容放行 (仅本次调用)
            else:
                a = 0; blocked = RHO
        flip = 0.0
        if a != 0:
            d = 1 if a in (1, 2) else -1
            ld = 1 if self.last_real in (1, 2) else (-1 if self.last_real in (3, 4) else 0)
            flip = 1.0 if (ld != 0 and d != ld) else 0.0
            self.last_real = a
        c0, m0 = self.cpu_cap, self.mem_cap
        ns, r, done, _ = super().step(a)
        self.enforce_budget = True
        if self.cpu_cap != c0 or self.mem_cap != m0:
            self.since_op = 0; r -= EnvB.LAM + EnvB.MU * flip      # 真实操作 / 反向操作
        else:
            self.since_op += 1
        r -= blocked
        if EnvB.W:                                               # 与评估成本公式同比例的每步代价
            h = self.hist[-1]
            c = ((5.0 if h['eff_lat'] > LAT_SLA else 0.0) + (3.0 if h['eff_cpu'] > 80 else 0.0)
                 + (3.0 if h['eff_mem'] > 85 else 0.0) + 0.01 * h['eff_lat']
                 + 6.0 * (h['cpu_cap'] + h['mem_cap']))
            r -= EnvB.W * c / 100.0
        return ns, r, done, {}
'''
# 论文消融用: 默认行为与原来完全一致, 仅 --variant 显式指定时才改变
ENV_SRC = ENV_SRC.replace('STAB', 'STAB_EFF').replace('1.0 + 1e-6', 'FLOOR + 1e-6')
ENV_SRC = ENV_SRC.replace('(2.0 * STAB_EFF)', '(2.0 * max(STAB_EFF, 1))')
ENV_SRC = ENV_SRC.replace('min(pace, 2.0) / 2.0', '(0.0 if NO_PACE else min(pace, 2.0) / 2.0)')
g.update(STAB=STAB, RHO=RHO, STAB_EFF=STAB, FLOOR=1.0, NO_PACE=False)
exec(compile(ENV_SRC, MAIN + ':EnvB', 'exec'), g)
EnvB, AC = g['EnvB'], g['AC']

# ---------------- 预测器 ----------------
CK = 'ckpt_final_preds'
def load_preds(name):
    out = []
    for i in range(3):
        z = np.load(f'{CK}/{name}_{i}.npz')
        out.append({int(k): v for k, v in zip(z['keys'], z['vals'])})
    return tuple(out)
def oracle(series):
    d = {}
    for idx in range(SEQ, N, DEC):
        p = series[idx:idx + PRED].astype(float)
        if len(p) < PRED: p = np.pad(p, (0, PRED - len(p)), mode='edge')
        d[idx] = p
    return d
DEEP = sorted(n for n in {f.rsplit('_', 1)[0] for f in os.listdir(CK) if f.endswith('.npz')}
              if all(os.path.exists(f'{CK}/{n}_{i}.npz') for i in range(3)))
PREDS = {n: load_preds(n) for n in DEEP}
PREDS['oracle'] = tuple(oracle(s) for s in (g['requests_raw'], g['latency_raw'], g['cpu_raw']))
PRED_ALL = [None] + DEEP + ['oracle']
def use(pn):
    g['available_predictors'].clear()
    if pn is not None: g['available_predictors'][pn] = PREDS[pn]
def name_of(pn): return 'no_pred' if pn is None else pn

# ---------------- 统一评估: 完整运行一次, 按窗口统计 ----------------
def metrics(h, w):
    h = [x for x in h if w[0] <= x['idx'] < w[1]]
    lats = np.array([x['eff_lat'] for x in h]); cpus = np.array([x['eff_cpu'] for x in h])
    mems = np.array([x['eff_mem'] for x in h]); tps = np.array([x['throughput'] for x in h])
    cc = np.array([x['cpu_cap'] for x in h]); mc = np.array([x['mem_cap'] for x in h])
    act = np.array([x['action'] for x in h])
    lat_sla = float(np.mean(lats > SLA) * 100); cpu_sla = float(np.mean(cpus > 80) * 100)
    mem_sla = float(np.mean(mems > 85) * 100)
    su = int(np.sum((act == 1) | (act == 2))); sd = int(np.sum((act == 3) | (act == 4))); ops = su + sd
    cost = (lat_sla * 5 + cpu_sla * 3 + mem_sla * 3 + float(np.mean(lats)) * 0.01
            + ops * 0.05 * (3227.0 / N) + float(np.mean(cc + mc)) * 6)
    return {'lat_sla': round(lat_sla, 3), 'cpu_sla': round(cpu_sla, 3), 'mem_sla': round(mem_sla, 3),
            'mean_lat': round(float(np.mean(lats)), 2), 'p95_lat': round(float(np.percentile(lats, 95)), 2),
            'mean_tp': round(float(np.mean(tps)), 2), 'avg_cpu_cap': round(float(np.mean(cc)), 3),
            'avg_mem_cap': round(float(np.mean(mc)), 3), 'scale_up': su, 'scale_down': sd, 'total_ops': ops,
            'cost': round(float(cost), 3)}

def run_env(act, up, pn, B):
    EnvB.MAX_OPS = B; use(pn)
    env = EnvB(use_pred=up, predictor_name=pn); s = env.reset(); done = False
    while not done:
        s, r, done, _ = env.step(act(env, s))
        if s is None: break
    h = env.hist
    out = {'full': metrics(h, FULL_W), 'val': metrics(h, VAL_W), 'test': metrics(h, TEST_W)}
    for v in out.values(): v['over_budget'] = max(0, out['full']['total_ops'] - B)
    return out

def better(a, b):
    """旧规则 (不再使用), 保留仅作说明: SLA -> cost -> P95 -> 操作数。
    问题: 当所有候选的 SLA 都为 0 时退化为"成本越低越好", 而成本公式中容量权重远大于延迟, 会选出延迟最差的候选。"""
    if b is None: return True
    if abs(a['lat_sla'] - b['lat_sla']) > T_SLA: return a['lat_sla'] < b['lat_sla']
    if abs(a['cost'] - b['cost']) > T_COST: return a['cost'] < b['cost']
    if abs(a['p95_lat'] - b['p95_lat']) > T_P95: return a['p95_lat'] < b['p95_lat']
    return a['total_ops'] < b['total_ops']
# 现行择优规则 (只用于验证窗口): 在报告使用的五项指标上分别排名, 取平均名次最小者
# (SLA 违规率、平均延迟、P95、成本越低越好; 吞吐越高越好)。操作数不参与选择, 由统一预算约束。
RANK_KEYS = [('lat_sla', -1), ('mean_lat', -1), ('p95_lat', -1), ('cost', -1), ('mean_tp', 1)]
def rank_scores(ms):
    sc = [0.0] * len(ms)
    for k, sgn in RANK_KEYS:
        order = sorted(range(len(ms)), key=lambda i: -sgn * ms[i][k])
        for r, i in enumerate(order): sc[i] += r + 1
    return [x / len(RANK_KEYS) for x in sc]
def pick(cands, get):
    """返回候选中验证窗口五项指标平均名次最小者的下标 (并列时取列表中靠前者)"""
    sc = rank_scores([get(c) for c in cands])
    return min(range(len(cands)), key=lambda i: sc[i])
def avg(per): return {k: round(float(np.mean([p[k] for p in per])), 3) for k in METRICS}
def std(per): return {k: round(float(np.std([p[k] for p in per])), 3) for k in METRICS}
def pack(per):
    return {'per_seed': per, 'mean': avg(per), 'std': std(per),
            'over_budget': round(float(np.mean([p['over_budget'] for p in per])), 2)}
def single(res, B):
    return {'budget': B, 'full': res['full'], 'val': res['val'], 'test': pack([res['test']]),
            'over_budget': max(0, res['full']['total_ops'] - B)}
def save(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
def fmt(m):
    return 'SLA=%5.2f 延迟=%5.1f P95=%6.1f 吞吐=%6.1f cost=%6.2f ops=%3d' % (
        m['lat_sla'], m['mean_lat'], m['p95_lat'], m['mean_tp'], m['cost'], m['total_ops'])

# ---------------- 规则 ----------------
def make_rule(up_mult, cpu_up, use_eff):
    up_lat, mem_lat = up_mult * SLA, 0.625 * SLA
    def f(env, s):
        cpu, mem, lat, plt = s[4] * 100, s[5] * 100, s[1] * 600, s[9] * 600
        cpu_cap, mem_cap = s[6] * 3, s[7] * 3
        if s[14] <= 0: return 0
        if use_eff and s[11] < 0 and mem > 85: return 2
        if lat > up_lat or plt > up_lat: return 1
        if cpu > cpu_up or plt > up_lat * 0.875: return 1
        if use_eff and s[11] < 0: return 1
        if (lat > mem_lat or plt > mem_lat) and mem_cap < 2.0: return 2
        if cpu < 30 and cpu_cap > 1.3: return 3
        if lat < 100 and plt < 100 and mem_cap > 1.5: return 4
        return 0
    return f
ORIG = (1.0, 70, 0)                                   # 等价于内核 rule_p
RULE_GRID = [(m, c, e) for m in (1.0, 0.875, 0.75) for c in (70, 80) for e in (0, 1)]

def simple_rule(use_pred):
    def f(env, s):
        cpu, mem = s[4] * 100, s[5] * 100
        if s[14] <= 0: return 0
        if s[11] < 0 and mem > 85: return 2
        if cpu > 80 or s[11] < 0: return 1
        if use_pred and (s[8] * 100 > 80 or s[9] * 600 > SLA): return 1
        if mem > 85: return 2
        if cpu < 30 and s[6] * 3 > 1.0: return 3
        if mem < 30 and s[7] * 3 > 1.0: return 4
        return 0
    return f

if MODE == 'rules':
    part = opt('--out', 'fair_rules_part%d.json' % int(opt('--shard', 0)))
    res = json.load(open(part, encoding='utf-8')) if os.path.exists(part) else {}
    for B, pn in sharded([(B, pn) for B in BUDGETS for pn in PRED_ALL]):
        nm = name_of(pn); up = pn is not None
        res[f'B{B}|Rule(原)+{nm}'] = single(run_env(lambda e, s: g['rule_p'](s), up, pn, B), B)
        cands = []
        for p in RULE_GRID:
            r = run_env(make_rule(*p), up, pn, B); cands.append({'params': p, 'val': r['val']})
        best = cands[pick(cands, lambda c: c['val'])]
        r = run_env(make_rule(*best['params']), up, pn, B)
        res[f'B{B}|Rule(验证段调参)+{nm}'] = dict(single(r, B), params=best['params'],
                                                    candidates=[{'params': c['params'], **c['val']} for c in cands])
        if pn is None: res[f'B{B}|SimpleRule+no_pred'] = single(run_env(simple_rule(False), False, None, B), B)
        else: res[f'B{B}|SimpleRule+{nm}'] = single(run_env(simple_rule(True), True, pn, B), B)
        print('  B=%d %-14s 原: %s | 调参%s: %s (%ds)' % (
            B, nm, fmt(res[f'B{B}|Rule(原)+{nm}']['test']['mean']), best['params'],
            fmt(r['test']), time.time() - t0))
        save(part, res)
    sys.exit(0)

# ---------------- MPC (与 mpc_decision_rank.py 相同实现) ----------------
def make_mpc_factory():
    conc_raw, CV, LV, STEP = g['conc_raw'], g['CONC_VALS'], g['LAT_VALS'], g['STEP_SIZE']
    def inv_lookup(lat):
        if lat <= LV[0]: return float(CV[0])
        if lat >= LV[-1]: return float(CV[-1])
        j = int(np.searchsorted(LV, lat)); lo, hi = max(0, j - 1), min(len(LV) - 1, j)
        d = LV[hi] - LV[lo]; a = (lat - LV[lo]) / d if d > 1e-9 else 0.0
        return float(CV[lo] * (1 - a) + CV[hi] * a)
    def make_mpc(p3, oracle_mode=False):
        lp = p3[1] if p3 is not None else None
        def scene(i):
            out = []
            for k in range(3):
                st = i + k * DEC
                if oracle_mode:
                    seg = conc_raw[st:st + PRED].astype(float)
                    if len(seg) == 0: seg = np.full(PRED, float(conc_raw[-1]))
                    elif len(seg) < PRED: seg = np.pad(seg, (0, PRED - len(seg)), mode='edge')
                    out.append(seg)
                else:
                    v = lp.get(st)
                    out.append(np.zeros(PRED) if v is None else
                               np.array([inv_lookup(float(x)) for x in np.atleast_1d(v)[:PRED]]))
            return out
        def policy(env, s):
            sc = scene(env.idx); best_a, best_J = 0, float('inf'); cand = [0]
            if env.cpu_cap < 2.95: cand.append(1)
            if env.mem_cap < 2.95: cand.append(2)
            if env.cpu_cap - STEP >= 1.0: cand.append(3)
            if env.mem_cap - STEP >= 1.0: cand.append(4)
            cc0, mc0 = env.cpu_cap, env.mem_cap
            for a in cand:
                cc, mc = cc0, mc0
                if a == 1: cc = min(3.0, cc + STEP)
                elif a == 2: mc = min(3.0, mc + STEP)
                elif a == 3: cc = max(0.5, cc - STEP)
                elif a == 4: mc = max(0.5, mc - STEP)
                cd = deque(env.cpu_delay, maxlen=env.cpu_delay.maxlen); md = deque(env.mem_delay, maxlen=env.mem_delay.maxlen)
                cd.append(cc); md.append(mc); J = 0.0
                for k, seg in enumerate(sc):
                    ecc, emc = cd[0], md[0]; cap = 0.5 * (ecc + emc)
                    eff = np.clip(seg / max(cap, 0.1), CV[0], CV[-1]); lat = np.interp(eff, CV, LV)
                    J += 0.9 ** k * (500.0 * float(np.mean(lat > SLA)) + 0.01 * float(np.mean(lat))
                                    + 6.0 * max(0.0, (ecc + emc) - 2.0) + 50.0 * max(0.0, 2.0 - (ecc + emc)))
                    cd.append(cd[-1]); md.append(md[-1])
                if a != 0: J += 0.05 * (3227.0 / N) * len(sc)
                if J < best_J: best_J, best_a = J, a
            return best_a
        return policy
    return make_mpc

if MODE == 'mpc':
    make_mpc = make_mpc_factory()
    part = opt('--out', 'fair_mpc_part%d.json' % int(opt('--shard', 0)))
    res = json.load(open(part, encoding='utf-8')) if os.path.exists(part) else {}
    for B, pn in sharded([(B, pn) for B in BUDGETS for pn in DEEP + ['oracle']]):
        r = run_env(make_mpc(None, True) if pn == 'oracle' else make_mpc(PREDS[pn]), True, pn, B)
        res[f'B{B}|MPC+{pn}'] = single(r, B)
        print('  B=%d MPC+%-14s %s (%ds)' % (B, pn, fmt(r['test']), time.time() - t0))
        save(part, res)
    sys.exit(0)

STATIC_NAMES = ['HistoricalMean', 'LastValue', 'EMA', 'LinearTrend', 'SeasonalNaive',
                'AR5_OLS', 'Ridge', 'RandomForest', 'ShallowMLP', 'ARIMA_sparse']

def build_static_predictor(name):
    S3 = (g['requests_raw'], g['latency_raw'], g['cpu_raw'])
    IDXS = list(range(SEQ, N, DEC)); TRAIN_END = int(N * 0.8)
    truthY = [np.array([np.pad(s[i:i + PRED], (0, max(0, PRED - len(s[i:i + PRED]))), mode='edge')
                        for i in IDXS], dtype=np.float32) for s in S3]
    trip = []
    for k, ser in enumerate(S3):
        lagX = np.array([ser[i - 24:i] for i in IDXS], dtype=np.float32)
        P = np.zeros((len(IDXS), PRED), dtype=np.float32)
        if name == 'HistoricalMean':
            P[:] = float(np.mean(ser[:TRAIN_END]))
        elif name == 'LastValue':
            for j, i in enumerate(IDXS):
                h = ser[max(0, i - SEQ):i]; last = float(h[-1]) if len(h) else 0.0
                tr = float(h[-12:].mean() - h[-24:-12].mean()) if len(h) >= 24 else 0.0
                P[j] = np.maximum(0.0, last + tr * np.arange(1, PRED + 1) / PRED)
        elif name == 'EMA':
            a, e = 0.3, float(ser[0]); em = np.zeros(N, dtype=np.float32)
            for t in range(N): e = a * float(ser[t]) + (1 - a) * e; em[t] = e
            P[:] = em[IDXS][:, None]
        elif name == 'LinearTrend':
            for j, i in enumerate(IDXS):
                h = ser[max(0, i - 60):i]; x = np.arange(len(h), dtype=np.float32)
                b, a = np.polyfit(x, h, 1) if len(h) > 1 else (0.0, float(h[-1]))
                P[j] = np.maximum(0.0, a + b * (len(h) + np.arange(1, PRED + 1)))
        elif name == 'SeasonalNaive':
            for j, i in enumerate(IDXS):
                P[j] = ser[i - 3600:i - 3600 + PRED] if i - 3600 >= SEQ else ser[i - 1]
        elif name == 'AR5_OLS':
            L = 5
            for j, i in enumerate(IDXS):
                h = ser[max(0, i - 336):i].astype(np.float64)
                A = np.array([h[t:t + L] for t in range(len(h) - L)]); b = h[L:]
                w = np.linalg.lstsq(A, b, rcond=None)[0]
                cur = list(h[-L:]); pr = []
                for _ in range(PRED):
                    v = float(np.dot(cur[-L:], w)); pr.append(v); cur.append(v)
                P[j] = np.array(pr)
        elif name in ('Ridge', 'RandomForest', 'ShallowMLP'):
            m = int(len(IDXS) * TRAIN_END / N)
            Xtr, Ytr = lagX[:m], truthY[k][:m]
            if name == 'Ridge':
                from sklearn.linear_model import Ridge
                P = Ridge(alpha=1.0).fit(Xtr, Ytr).predict(lagX).astype(np.float32)
            elif name == 'RandomForest':
                from sklearn.ensemble import RandomForestRegressor
                P = RandomForestRegressor(n_estimators=25, max_depth=8, n_jobs=1,
                                          random_state=42).fit(Xtr, Ytr).predict(lagX).astype(np.float32)
            else:
                torch.manual_seed(42)
                net = nn.Sequential(nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, PRED))
                opti = torch.optim.Adam(net.parameters(), lr=1e-3)
                xt, yt = torch.FloatTensor(Xtr), torch.FloatTensor(Ytr)
                for _ in range(30):
                    for t in range(0, len(xt), 256):
                        loss = F.mse_loss(net(xt[t:t + 256]), yt[t:t + 256])
                        opti.zero_grad(); loss.backward(); opti.step()
                with torch.no_grad(): P = net(torch.FloatTensor(lagX)).numpy()
        elif name == 'ARIMA_sparse':
            from statsmodels.tsa.arima.model import ARIMA
            step, last = 28, None
            for j, i in enumerate(IDXS):
                if j % step == 0:
                    h = ser[max(0, i - 200):i].astype(float)
                    try: last = np.asarray(ARIMA(h, order=(2, 0, 1), trend='n').fit().forecast(PRED), dtype=np.float32)
                    except Exception: last = np.full(PRED, float(h[-1]), np.float32)
                P[j] = last
        P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
        trip.append({i: P[j].astype(np.float32) for j, i in enumerate(IDXS)})
    return tuple(trip)

# ---------------- 补齐对照: 静态预测器 (Rule/MPC) + 工业基线 ----------------
# 静态预测器与工业基线的实现沿用 extra_baselines.py, 但放入与主实验相同的预算/缩容约束环境。
if MODE == 'supplement':
    make_mpc = make_mpc_factory()
    part = opt('--out', 'fair_supplement_part0.json')
    res = json.load(open(part, encoding='utf-8')) if os.path.exists(part) else {}
    B = 300
    S3 = (g['requests_raw'], g['latency_raw'], g['cpu_raw'])
    IDXS = list(range(SEQ, N, DEC))
    TRAIN_END = int(N * 0.8)
    truthY = [np.array([np.pad(s[i:i + PRED], (0, max(0, PRED - len(s[i:i + PRED]))), mode='edge')
                        for i in IDXS], dtype=np.float32) for s in S3]

    def build_static(name):
        trip = []
        for k, ser in enumerate(S3):
            lagX = np.array([ser[i - 24:i] for i in IDXS], dtype=np.float32)
            P = np.zeros((len(IDXS), PRED), dtype=np.float32)
            if name == 'HistoricalMean':
                P[:] = float(np.mean(ser[:TRAIN_END]))
            elif name == 'LastValue':
                for j, i in enumerate(IDXS):
                    h = ser[max(0, i - SEQ):i]; last = float(h[-1]) if len(h) else 0.0
                    tr = float(h[-12:].mean() - h[-24:-12].mean()) if len(h) >= 24 else 0.0
                    P[j] = np.maximum(0.0, last + tr * np.arange(1, PRED + 1) / PRED)
            elif name == 'EMA':
                a, e = 0.3, float(ser[0]); em = np.zeros(N, dtype=np.float32)
                for t in range(N): e = a * float(ser[t]) + (1 - a) * e; em[t] = e
                P[:] = em[IDXS][:, None]
            elif name == 'LinearTrend':
                for j, i in enumerate(IDXS):
                    h = ser[max(0, i - 60):i]; x = np.arange(len(h), dtype=np.float32)
                    b, a = np.polyfit(x, h, 1) if len(h) > 1 else (0.0, float(h[-1]))
                    P[j] = np.maximum(0.0, a + b * (len(h) + np.arange(1, PRED + 1)))
            elif name == 'SeasonalNaive':
                for j, i in enumerate(IDXS):
                    P[j] = ser[i - 3600:i - 3600 + PRED] if i - 3600 >= SEQ else ser[i - 1]
            elif name == 'AR5_OLS':
                L = 5
                for j, i in enumerate(IDXS):
                    h = ser[max(0, i - 336):i].astype(np.float64)
                    A = np.array([h[t:t + L] for t in range(len(h) - L)]); b = h[L:]
                    w = np.linalg.lstsq(A, b, rcond=None)[0]
                    cur = list(h[-L:]); pr = []
                    for _ in range(PRED):
                        v = float(np.dot(cur[-L:], w)); pr.append(v); cur.append(v)
                    P[j] = np.array(pr)
            elif name in ('Ridge', 'RandomForest', 'ShallowMLP'):
                m = int(len(IDXS) * TRAIN_END / N)
                Xtr, Ytr = lagX[:m], truthY[k][:m]
                if name == 'Ridge':
                    from sklearn.linear_model import Ridge
                    P = Ridge(alpha=1.0).fit(Xtr, Ytr).predict(lagX).astype(np.float32)
                elif name == 'RandomForest':
                    from sklearn.ensemble import RandomForestRegressor
                    mdl = RandomForestRegressor(n_estimators=25, max_depth=8, n_jobs=1, random_state=42).fit(Xtr, Ytr)
                    P = mdl.predict(lagX).astype(np.float32)
                else:
                    torch.manual_seed(42)
                    net = nn.Sequential(nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, PRED))
                    opti = torch.optim.Adam(net.parameters(), lr=1e-3)
                    xt, yt = torch.FloatTensor(Xtr), torch.FloatTensor(Ytr)
                    for _ in range(30):
                        for t in range(0, len(xt), 256):
                            loss = F.mse_loss(net(xt[t:t + 256]), yt[t:t + 256])
                            opti.zero_grad(); loss.backward(); opti.step()
                    with torch.no_grad(): P = net(torch.FloatTensor(lagX)).numpy()
            elif name == 'ARIMA_sparse':
                from statsmodels.tsa.arima.model import ARIMA
                step, last = 28, None
                for j, i in enumerate(IDXS):
                    if j % step == 0:
                        h = ser[max(0, i - 200):i].astype(float)
                        try: last = np.asarray(ARIMA(h, order=(2, 0, 1), trend='n').fit().forecast(PRED), dtype=np.float32)
                        except Exception: last = np.full(PRED, float(h[-1]), np.float32)
                    P[j] = last
            P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
            trip.append({i: P[j].astype(np.float32) for j, i in enumerate(IDXS)})
        return tuple(trip)

    for name in ['HistoricalMean', 'LastValue', 'EMA', 'LinearTrend', 'SeasonalNaive',
                 'AR5_OLS', 'Ridge', 'RandomForest', 'ShallowMLP', 'ARIMA_sparse']:
        try:
            PREDS[name] = build_static(name)
            res[f'B{B}|Rule(原)+{name}'] = single(run_env(lambda e, s: g['rule_p'](s), True, name, B), B)
            res[f'B{B}|MPC+{name}'] = single(run_env(make_mpc(PREDS[name]), True, name, B), B)
            print('  静态预测器 %-16s Rule: %s | MPC: %s (%ds)' % (
                name, fmt(res[f'B{B}|Rule(原)+{name}']['full']), fmt(res[f'B{B}|MPC+{name}']['full']), time.time() - t0))
        except Exception as e:
            print('  静态预测器 %s 失败: %r' % (name, e))
        save(part, res)

    STEP = g['STEP_SIZE']
    def hpa_policy():
        st = {'last': -10 ** 9}
        def f(env, s):
            cpu = float(s[4]) * 100
            if env.idx - st['last'] < 10 * DEC: return 0
            if cpu > 60 and env.cpu_cap < 2.95: st['last'] = env.idx; return 1
            if cpu < 30 and env.cpu_cap - STEP >= 0.5: st['last'] = env.idx; return 3
            return 0
        return f
    def reactive(env, s):
        lat = float(s[1]) * 600
        if lat > SLA and env.cpu_cap < 2.95: return 1
        if lat < 100 and env.cpu_cap - STEP >= 0.5: return 3
        return 0
    def target_tracking(env, s):
        cpu = float(s[4]) * 100; cur = env.cpu_cap
        want = np.clip(cpu / 60.0, 0.6, 2.8)
        if want > cur + 0.15 and cur < 2.95: return 1
        if want < cur - 0.15 and cur > 0.55: return 3
        return 0
    for nm, pol in [('NoOp', lambda e, s: 0), ('K8s HPA', hpa_policy()),
                    ('Reactive(延迟触发)', reactive), ('TargetTracking', target_tracking)]:
        res[f'B{B}|Baseline+{nm}'] = single(run_env(pol, False, None, B), B)
        print('  工业基线 %-18s %s (%ds)' % (nm, fmt(res[f'B{B}|Baseline+{nm}']['full']), time.time() - t0))
        save(part, res)
    sys.exit(0)

# ---------------- DQN ----------------
DOUBLE = True
class DQN2:
    def __init__(self, sd, na, lr=3e-4, gamma=0.99, cap=100000, batch=64, warm=2000, sync=500):
        self.net = AC(sd, na); self.target = AC(sd, na)
        self.target.load_state_dict(self.net.state_dict()); self.target.eval()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.batch, self.warm, self.sync = gamma, batch, warm, sync
        self.buf = deque(maxlen=cap); self.n = 0; self.na = na
    def act(self, s, eps):
        if random.random() < eps: return random.randrange(self.na)
        with torch.no_grad(): return int(self.net(torch.from_numpy(s).unsqueeze(0))[0].argmax())
    def push(self, s, a, r, ns):
        self.buf.append((s, a, r, 0.0 if ns is not None else 1.0, ns if ns is not None else np.zeros_like(s)))
    def update(self):
        if len(self.buf) < self.warm: return
        b = random.sample(list(self.buf), self.batch)
        S = torch.from_numpy(np.stack([d[0] for d in b])); A = torch.tensor([d[1] for d in b])
        R = torch.tensor([d[2] for d in b], dtype=torch.float32); D = torch.tensor([d[3] for d in b])
        S2 = torch.from_numpy(np.stack([d[4] for d in b]))
        with torch.no_grad():
            a2 = (self.net if DOUBLE else self.target)(S2)[0].argmax(1, keepdim=True)
            y = R + self.gamma * self.target(S2)[0].gather(1, a2).squeeze(1) * (1 - D)
        q = self.net(S)[0].gather(1, A.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.5); self.opt.step()
        self.n += 1
        if self.n % self.sync == 0: self.target.load_state_dict(self.net.state_dict())

def rand_start():
    return TRAIN_LO + DEC * random.randrange((TRAIN_HI - TRAIN_LO) // DEC - EP_LEN)

def train_seed(up, pn, seed, B, lam, mu, steps):
    """返回 (验证窗口最优检查点的模型参数, 选中步数, 该检查点的各窗口指标, 各检查点验证记录)"""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    EnvB.MAX_OPS = B; EnvB.LAM = lam; EnvB.MU = mu
    env = EnvB(use_pred=up, predictor_name=pn)
    agent = DQN2(env.state_dim, env.n_actions, lr=HP['lr'], gamma=HP['gamma'])
    s = env.start(rand_start()); cks = []; hist = []
    for t in range(1, steps + 1):
        eps = max(EPS_END, 1.0 - (1.0 - EPS_END) * t / (EPS_FRAC * steps))
        a = agent.act(s, eps)
        ns, r, done, _ = env.step(a)
        agent.push(s, a, 0.1 * r, ns); agent.update()
        if done or t % EP_LEN == 0: s = env.start(rand_start())
        else: s = ns
        if t in CKPTS:
            st = {k: v.clone() for k, v in agent.net.state_dict().items()}
            w = run_net(st, up, pn, B)
            hist.append([t, w['val']['lat_sla'], w['val']['cost'], w['val']['p95_lat'], w['val']['total_ops']])
            cks.append((st, t, w))
    best = cks[pick(cks, lambda c: c[2]['val'])]
    return best + (hist,)

def run_net(st, up, pn, B):
    net = AC(21, 5); net.load_state_dict(st); net.eval()
    def act(env, s):
        with torch.no_grad(): return int(net(torch.from_numpy(s).unsqueeze(0))[0].argmax())
    return run_env(act, up, pn, B)

if MODE == 'select':
    B = int(opt('--budget', 300))
    lam, mu = (0.5, 1.0) if V2 else (float(opt('--lam', 2.0)), float(opt('--mu', 4.0)))   # v2 固定上一轮选定的操作惩罚
    if V2:
        EnvB.W = float(opt('--w', 0)); HP.update(lr=float(opt('--lr', 3e-4)), gamma=float(opt('--gamma', 0.99)))
    tag = ('B%d_w%g_lr%g_g%g' % (B, EnvB.W, HP['lr'], HP['gamma']) if V2 else 'B%d_l%g_m%g' % (B, lam, mu))
    print('  配置: %s' % tag)
    os.makedirs(SEL_DIR, exist_ok=True)
    per, hists = [], []
    for sd in (SEEDS if '--seeds' in ARGV else SEL_SEEDS):
        st, step, w, hist = train_seed(True, 'AdaDecompTST', sd, B, lam, mu, TOTAL_STEPS)
        per.append(w['val']); hists.append([sd, step, hist])
        print('   %s seed=%d step=%d 验证窗口: %s (%ds)' % (tag, sd, step, fmt(w['val']), time.time() - t0))
    save(f'{SEL_DIR}/{tag}.json', {'budget': B, 'lam': lam, 'mu': mu, 'w': EnvB.W, 'lr': HP['lr'], 'gamma': HP['gamma'],
                                   'per_seed': per, 'mean': avg(per), 'hist': hists})
    print('  => %s 验证窗口均值: %s' % (tag, fmt(avg(per))))
    sys.exit(0)

if MODE == 'choose':
    sel, rows = {}, []
    for B in BUDGETS:
        cands = []
        grid = ([(w, lr, gm) for w in W_LIST for lr in LR_LIST for gm in GAMMA_LIST] if V2 else
                [(lam, mu, 0.0) for lam in LAMBDAS for mu in MUS])
        for a, b_, c_ in grid:
            fn = (f'{SEL_DIR}/B{B}_w{a:g}_lr{b_:g}_g{c_:g}.json' if V2 else f'{SEL_DIR}/B{B}_l{a:g}_m{b_:g}.json')
            if os.path.exists(fn): cands.append(dict(json.load(open(fn, encoding='utf-8')), file=fn))
            else: print('  缺少选择结果:', fn)
        if not cands: print('  B=%d 没有选择结果' % B); sys.exit(1)
        cands.sort(key=lambda c: (c['w'], c['lr'], c['gamma']) if V2 else (c['lam'], c['mu']))
        best = cands[pick(cands, lambda c: c['mean'])]
        sel[str(B)] = {'lam': best['lam'], 'mu': best['mu'], 'w': best['w'], 'lr': best['lr'], 'gamma': best['gamma'],
                       'val_mean': best['mean'], 'file': best['file']}
        for c in cands:
            m = c['mean']
            rows.append([B, c['w'], c['lr'], c['gamma'], m['lat_sla'], m['cost'], m['p95_lat'], m['total_ops'],
                         int(c is best)])
        print('  B=%d 选中 W=%g lr=%g gamma=%g  验证窗口均值: %s  (候选 %d 组)' % (
            B, best['w'], best['lr'], best['gamma'], fmt(best['mean']), len(cands)))
    save(SELFILE, {'rule': '验证窗口五项指标 (SLA / 平均延迟 / P95 / cost / 吞吐) 的平均名次最小者', 'budgets': sel})
    with open('fair_dqn_selection_table_v2.csv' if V2 else 'fair_dqn_selection_table.csv', 'w', newline='',
              encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['budget', 'w', 'lr', 'gamma', 'val_sla', 'val_cost', 'val_p95', 'val_ops', 'selected']); w.writerows(rows)
    sys.exit(0)

if MODE == 'dqn':
    sel = json.load(open(SELFILE, encoding='utf-8'))['budgets']
    os.makedirs('ckpt_fair_dqn', exist_ok=True)
    part = opt('--out', 'fair_dqn_part%d.json' % int(opt('--shard', 0)))
    res = json.load(open(part, encoding='utf-8')) if os.path.exists(part) else {}
    for B, pn, sd in sharded([(B, pn, sd) for B in BUDGETS
                              for pn in [None] + DEEP + (['oracle'] if '--oracle' in ARGV else []) for sd in SEEDS]):
        up = pn is not None; lam, mu = sel[str(B)]['lam'], sel[str(B)]['mu']
        EnvB.W = sel[str(B)].get('w', 0.0)                      # 选中的奖励对齐权重与超参数
        HP.update(lr=sel[str(B)].get('lr', 3e-4), gamma=sel[str(B)].get('gamma', 0.99))
        key = f'B{B}|DQN+{name_of(pn)}'
        try:
            st, step, w, hist = train_seed(up, pn, sd, B, lam, mu, TOTAL_STEPS)
            torch.save(st, 'ckpt_fair_dqn/%s_seed%d.pt' % (key.replace('|', '_').replace('+', '_'), sd))
            e = res.setdefault(key, {'budget': B, 'lam': lam, 'mu': mu, 'w': EnvB.W, 'lr': HP['lr'], 'gamma': HP['gamma'],
                                      'val': [], 'full_per': [], 'valwin_per': [], 'test_per': []})
            e['val'].append([sd, step, hist]); e['full_per'].append(w['full'])
            e['valwin_per'].append(w['val']); e['test_per'].append(w['test'])
            print('     %s seed=%d step=%d 验证: %s | 测试: %s (%ds)' % (
                key, sd, step, fmt(w['val']), fmt(w['test']), time.time() - t0))
        except Exception as e:
            import traceback; traceback.print_exc(); res[key] = {'error': repr(e)}
        save(part, res)
    sys.exit(0)

# ---------------- 论文补充实验: 结构消融 / 静态预测器接入 DQN / 不同预算 ----------------
if MODE == 'paper':
    variant = opt('--variant', 'base')
    pn = opt('--predictor', 'D2STNet')
    if pn == 'no_pred': pn = None
    if pn in STATIC_NAMES:
        PREDS[pn] = build_static_predictor(pn)
        print('  静态预测器 %s 已构建 (%ds)' % (pn, time.time() - t0))
    if variant == 'nopace': g['NO_PACE'] = True
    if variant == 'nostab': g['STAB_EFF'] = 0
    if variant == 'nofloor': g['FLOOR'] = 0.5
    if variant == 'vanilla': DOUBLE = False
    EnvB.W = 20.0 if variant == 'w20' else 0.0
    sel = json.load(open(SELFILE, encoding='utf-8'))['budgets']
    part = opt('--out', 'fair_paper_part0.json')
    res = json.load(open(part, encoding='utf-8')) if os.path.exists(part) else {}
    for B in BUDGETS:
        if str(B) not in sel:
            print('  跳过预算 %d: 选中配置文件中没有该预算' % B); continue
        lam, mu = sel[str(B)]['lam'], sel[str(B)]['mu']
        if variant == 'w20': lam, mu = sel[str(B)]['lam'], sel[str(B)]['mu']
        key = ('B%d|DQN+%s' % (B, name_of(pn)) if variant == 'base' and pn not in STATIC_NAMES and pn is not None
               else 'B%d|Ablation+%s' % (B, variant) if variant != 'base'
               else 'B%d|Ablation+static_%s' % (B, pn) if pn in STATIC_NAMES
               else 'B%d|Ablation+no_pred' % B)
        for sd in SEEDS:
            st, step, w, hist = train_seed(pn is not None, pn, sd, B, lam, mu, TOTAL_STEPS)
            e = res.setdefault(key, {'budget': B, 'lam': lam, 'mu': mu, 'w': EnvB.W,
                                     'lr': HP['lr'], 'gamma': HP['gamma'], 'variant': variant,
                                     'predictor': name_of(pn), 'val': [], 'full_per': [], 'valwin_per': [], 'test_per': []})
            e['val'].append([sd, step, hist]); e['full_per'].append(w['full'])
            e['valwin_per'].append(w['val']); e['test_per'].append(w['test'])
            torch.save(st, 'ckpt_fair_dqn/%s_seed%d.pt' % (key.replace('|', '_').replace('+', '_'), sd))
            print('  %s seed=%d step=%d %s (%ds)' % (key, sd, step, fmt(w['test']), time.time() - t0))
            save(part, res)
    sys.exit(0)

# ---------------- 合并与排名 ----------------
if MODE == 'merge':
    sel = json.load(open(SELFILE, encoding='utf-8'))
    res = {}
    for pat in ('fair_rules_part*.json', 'fair_mpc_part*.json', 'fair_dqn_part*.json', 'fair_supplement_part*.json'):
        for fn in sorted(glob.glob(pat)): res.update(json.load(open(fn, encoding='utf-8')))
    # 新一轮 DQN 结果按 (预算, 预测器, 种子) 分片存放, 这里按策略合并后再覆盖旧结果
    for pat in ('fair_dqn5_part*.json', 'fair_dqn6_part*.json', 'fair_dqn7_part*.json', 'fair_paper_part*.json'):  # 后一轮的结果覆盖前一轮
        new = {}
        for fn in sorted(glob.glob(pat)):
            for k, v in json.load(open(fn, encoding='utf-8')).items():
                if 'error' in v: new[k] = v; continue
                e = new.setdefault(k, {'budget': v['budget'], 'lam': v['lam'], 'mu': v['mu'], 'w': v.get('w', 0.0),
                                       'lr': v.get('lr', 3e-4), 'gamma': v.get('gamma', 0.99), 'val': [], 'full_per': [],
                                       'valwin_per': [], 'test_per': []})
                for f in ('val', 'full_per', 'valwin_per', 'test_per'): e[f] += v[f]
        for k, e in new.items():
            if 'error' not in e:
                e['full'] = pack(e.pop('full_per')); e['val_win'] = pack(e.pop('valwin_per'))
                e['test'] = pack(e.pop('test_per'))
                if len(e['test']['per_seed']) != len(SEEDS):
                    print('  警告: %s 只有 %d 个种子的结果' % (k, len(e['test']['per_seed'])))
        res.update(new)
    errs = [k for k, v in res.items() if 'error' in v]
    save(OUT, {'experiment': 'fair_benchmark', 'config': {'DEC': DEC, 'STAB': STAB, 'RHO': RHO, 'budgets': BUDGETS,
               'seeds': SEEDS, 'total_steps': TOTAL_STEPS, 'dqn_selection': sel, 'train': [TRAIN_LO, TRAIN_HI],
               'valid_window': VAL_W, 'test_window': TEST_W, 'rule_grid': RULE_GRID}, 'results': res})
    def testmean(v): return v['test']['mean'] if 'test' in v else None
    def get(v, w):                       # DQN 的窗口指标带 mean/std, 规则类为单个种子的指标
        d = v.get(w)
        return None if d is None else d.get('mean', d)
    rows = []
    for k, v in sorted(res.items(), key=lambda kv: (kv[1]['budget'], kv[0])):
        if 'error' in v: continue
        for w in ('full', 'test'):
            m = get(v, w)
            if m is None: continue
            s = v[w].get('std', {})
            c, p = k.split('|')[1].split('+', 1)
            rows.append([v['budget'], k, c, p, w, m['lat_sla'], m['mean_lat'], m['p95_lat'], m['mean_tp'], m['cost'],
                         s.get('cost', ''), m['total_ops'], s.get('total_ops', ''),
                         v.get('over_budget', v['full']['over_budget']), m['scale_up'], m['scale_down'],
                         m['avg_cpu_cap'], m['avg_mem_cap'], str(v.get('params', '')) or str((v.get('lam'), v.get('mu')) or '')])
    with open(TABLE, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['budget', 'strategy', 'controller', 'predictor', 'window', 'sla', 'mean_lat', 'p95_lat', 'mean_tp',
                    'cost', 'cost_std', 'ops', 'ops_std', 'over_budget', 'scale_up', 'scale_down', 'avg_cpu_cap',
                    'avg_mem_cap', 'params'])
        w.writerows(rows)
    KEY = {'SLA': lambda m: m['lat_sla'], '平均延迟': lambda m: m['mean_lat'], 'P95': lambda m: m['p95_lat'],
           'cost': lambda m: m['cost'], '吞吐': lambda m: -m['mean_tp']}     # 升序排序: 前四项越低越好, 吞吐越高越好
    ranks = []
    for B in BUDGETS:
        for win in ('full', 'test'):
            it = [(k, v[win].get('mean', v[win])) for k, v in res.items() if 'error' not in v and v['budget'] == B and win in v]
            sc = {k: [] for k, _ in it}
            for name, key in KEY.items():
                order = sorted(it, key=lambda kv: key(kv[1]))
                for i, (k, m) in enumerate(order): sc[k].append(i + 1)
            for k, m in it:
                ranks.append([B, win, k, round(float(np.mean(sc[k])), 2), m['lat_sla'], m['mean_lat'], m['p95_lat'],
                              m['cost'], m['mean_tp'], m['total_ops'],
                              str(res[k].get('params', '') or (res[k].get('lam'), res[k].get('mu')) or '')])
    with open(RANKTABLE, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['budget', 'window', 'strategy', 'mean_rank', 'sla', 'mean_lat', 'p95_lat', 'cost', 'mean_tp',
                    'ops', 'params'])
        w.writerows(ranks)
    print('已合并 %d 条结果 (出错 %d 条) -> %s / %s / %s' % (len(res), len(errs), OUT, TABLE, RANKTABLE))
    for e in errs: print('  出错:', e)
    sys.exit(0)

print('用法见文件头: --rules / --mpc / --select / --choose / --dqn / --merge')
