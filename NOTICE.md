# Third-Party Notices and Source Attribution

This repository contains both project code and model/layer code adapted from prior open-source work. The following attributions are provided for transparency.

## Time-Series-Library (TSLib)

- Repository: https://github.com/thuml/Time-Series-Library
- License: MIT License, Copyright (c) 2021 THUML @ Tsinghua University
- License copy: `LICENSES/THUML-MIT.txt`

Shared layers and baseline model implementations follow the TSLib structure and/or adapt TSLib code, including `models/PatchTST.py`, `models/TimeXer.py`, `models/Autoformer.py`, `models/TimesNet.py`, `models/iTransformer.py`, `models/DLinear.py`, `models/Informer.py`, `models/TemporalFusionTransformer.py`, `models/MICN.py`, `models/SST.py`, `models/GRU.py`, and modules under `layers/` and `utils/masking.py`. Original paper citations for the baseline methods are:

- Informer: H. Zhou et al., AAAI 2021.
- Autoformer: H. Wu et al., NeurIPS 2021.
- DLinear: A. Zeng et al., AAAI 2023.
- PatchTST: Y. Nie et al., ICLR 2023.
- TimesNet: H. Wu et al., ICLR 2023.
- iTransformer: Y. Liu et al., ICLR 2024.
- TimeXer: Y. Wang et al., “TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables,” NeurIPS 2024, arXiv:2402.19072.
- TFT: B. Lim et al., International Journal of Forecasting, 2021.

## D2STNet and AdaDecompTST

`models/D2STNet.py` is the source file for the forecasting network used by Vela; its filename is retained for code-history and import compatibility. The paper presents the complete method under the name Vela. `models/AdaDecompTST.py` is a separate local project implementation. The folder named `D2STNet_release` in the original working directory is a different snapshot and is not part of this repository. Its README uses a separate “research and review purposes only” statement, and its D2STNet source differs from `models/D2STNet.py`; the two versions should not be mixed when documenting experimental provenance.

## Project-specific controller and simulation code

`fair_benchmark.py` and `unified_fair_experiment_formal24h.py` are project-specific controller and replay-simulation scripts. They are provided as an archival snapshot, together with the model implementations, to document the method described in the manuscript. They require external trace and prediction-cache files that are not included here.
