# LHCb τ → μμμ decay classifier

**Status: in progress.** The metrics and the data loading are done and tested. No model has
been trained yet, so there are no results to report.

I am building an XGBoost classifier with SHAP explanations on the data from Kaggle's 2015
["Flavours of Physics"](https://www.kaggle.com/c/flavours-of-physics) challenge. It has to
pass the challenge's two physics checks: it must treat real data and simulation alike, and
its output must not depend on the reconstructed mass.

## What works now

- `src/tau3mu/metrics.py`: the three competition metrics, written from their definitions.
  I compared them with the challenge's original Python 2 code on random inputs, and they
  agree to better than 1e-9.
- `src/tau3mu/features.py`: the list of columns that no model may use, with the reasons.
- `src/tau3mu/data.py`: download, column checks and a parquet cache.

| Metric | Measures | Requirement |
|---|---|---|
| Weighted ROC AUC | separation of signal and background | none, reported only |
| Weighted Kolmogorov-Smirnov distance | real data vs simulation in the control channel | < 0.09 |
| Cramér-von Mises | dependence on the reconstructed mass | < 0.002 |

A perfect classifier has a weighted AUC of 1. A random one has 0.7, not 0.5, because the
metric gives the most weight to the part of the ROC curve with low signal efficiency.

## Setup

You need [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/krish2248/lhcb-tau-3mu.git
cd lhcb-tau-3mu
uv sync
uv run pytest
```

The tests use synthetic inputs and do not need the Kaggle data.

To download the data, accept the
[competition rules](https://www.kaggle.com/c/flavours-of-physics/rules), log in with
`uv run kaggle auth login`, and run `uv run tau3mu data`. The data are not part of this
repository.

## Affiliation

This is a personal project. It is not affiliated with LHCb or CERN, and it is not an LHCb
result.
