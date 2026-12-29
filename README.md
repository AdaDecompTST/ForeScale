# ForeScale Code Snapshot

This repository accompanies the manuscript **“D2STNet and ForeScale: A Decomposition-Based Forecasting Model within a Budget-Aware Auto-Scaling Framework.”** D2STNet is the proposed forecasting architecture; ForeScale is the replay-based system framework that uses its forecasts with a separately trained Double DQN controller. This repository is a versioned snapshot of model implementations and replay-simulation/controller code.

## Scope

Included:

- `models/D2STNet.py` — the proposed **D2STNet** forecasting architecture, used as the forecasting component of **ForeScale**.
- `models/PatchTST.py`, `models/TimeXer.py`, and `models/Autoformer.py` — forecasting baselines reported in the manuscript's forecasting comparison.
- Related background or legacy model implementations: AdaDecompTST, TimesNet, iTransformer, DLinear, Informer, TemporalFusionTransformer, MICN, SST, and GRU.
- Shared neural network layers in `layers/` and `utils/masking.py`.
- `fair_benchmark.py` and `unified_fair_experiment_formal24h.py` — the replay-simulation and controller code snapshot, including the Double DQN implementation (`DQN2`) and baseline policy code.

Not included:

- The MCP-associated controlled-load workload trace (`dataset/mcp_formal24h_metrics.csv`).
- Prediction caches (`ckpt_final_preds/`), trained checkpoints, raw result logs, or intermediate evaluation files.
- The full historical experiment tree, old protocol variants, or embedded Python environments.

Consequently, this repository is **not a self-contained one-click reproduction package for the numerical results**. The trace, prediction caches, and some recorded configurations are required to run the full evaluation pipeline and are not redistributed here because their collection provenance and redistribution permissions have not been fully established.

## Important code-status notes

- The `models/D2STNet.py` file is the current local source snapshot. The mapping between this source revision and all historical checkpoints used to produce recorded predictions has not been fully verified.
- D2STNet is proposed as a forecasting architecture with patch embedding, trend--seasonal decomposition, frequency-guided two-dimensional seasonal processing, multi-scale trend encoding, global temporal processing, and learned fusion. In the current `models/D2STNet.py`, however, the residual input computed in the main model is algebraically zero up to numerical rounding; a biased encoder may still produce a non-zero output. The reported auto-scaling results do not isolate the causal contribution of D2STNet or independently validate each branch.
- Although `layers/RevIN.py` is supplied as a shared layer (it is used by `models/SST.py`), the current `models/D2STNet.py` does not import or call RevIN.
- The simulation changes normalized CPU/memory capacity variables in a replay environment. It does **not** execute real OS quotas, replica changes, or a Kubernetes/MCP deployment. Labels such as “K8s HPA” in the code refer to a simulated baseline policy, not a live cluster experiment.
- `fair_benchmark.py` loads `unified_fair_experiment_formal24h.py` and expects the data and cache paths above. It also inherits historical model imports that are not all used in the manuscript's main comparison.
- The default discount factor in `fair_benchmark.py` is not the main recorded setting (`gamma = 0.995`). Use the recorded configuration files and version information from the experimental archive when matching the manuscript; do not treat the default arguments as the main configuration.

These statements follow the manuscript's stated limitations. They are not replaced by the availability of source code.

## Repository layout

```text
.
├── models/                         # forecasting model implementations
├── layers/                         # shared neural network layers
├── utils/                          # masking utilities
├── fair_benchmark.py               # controller / evaluation entry snapshot
├── unified_fair_experiment_formal24h.py  # replay-simulation kernel snapshot
├── requirements.txt
├── LICENSE
├── NOTICE.md
└── README.md
```

## Environment

Python 3.10 and PyTorch 2.x are recommended. A minimal dependency list is provided in `requirements.txt`; it covers the imports needed by the model modules and simulation scripts. Exact versions used in the original recorded runs should be taken from the experimental archive when available.

The model modules can be syntax-checked or imported directly after installing the dependencies. The full simulation scripts cannot run without the workload trace and prediction cache files listed above.

## License and attribution

Project contributions are released under the MIT License in `LICENSE`. Several baseline models and shared layers derive from the Time-Series-Library ecosystem; their upstream attribution and license notice are preserved in `NOTICE.md` and `LICENSES/THUML-MIT.txt`. See those files before redistributing or reusing the code.

## Citation

Please cite the ForeScale manuscript when using this code. A formal DOI or publication citation should be added only after the manuscript is published and a persistent archive is created.
