# Shared-Parameter Bayesian Belief for Multi-UAV Maritime Search (SPB)

Official code, frozen pre-registered experiment plans, aggregated and episode-level results, and verification scripts for the manuscript:

> **Shared-parameter Bayesian belief for multi-UAV maritime search of co-drifting survivors: Evaluation on recorded drifter trajectories**  
> Lingchen Fu, Han Yao, and Xuefeng Du\*  
> *(Submitted to Ocean Engineering)*

## Overview

When multiple targets drift from the same maritime incident, a large fraction of their short-term forecast error relative to gridded ocean current and wind analyses is shared across targets. **SPB** represents this shared drift error using a nested particle filter:

- **Negative evidence (misses)** reweights candidate shared drift histories (`b`, `λ`, `φ`, `x₀`) across outer ensemble members.
- **Positive evidence (a confirmed position)** translates the remaining targets' particle clouds through a structured ensemble Kalman update (`src/sbsar/belief/detection.py`), followed by recomputation of cumulative miss likelihoods along the translated paths and Liu–West / Metropolis–Hastings rejuvenation.
- **Hierarchical leeway (B4)** adds per-particle individual leeway offsets (`σ_ν = 0.005`) to protect transfer when survivors belong to different leeway classes.
- The belief exposes a weighted particle set to the network-free physics anchor planner (reused unchanged from our companion EAAI manuscript, Du et al., 2026) and alternative planners (ACO, PVF-greedy, sector search, expanding square).

## Repository Structure

```text
SPB-Maritime-SAR/
├── src/
│   ├── sbsar/
│   │   ├── belief/          # NestedPF (B0–B5), EnKF positive update, backward/ensemble baselines
│   │   ├── policies/        # Anchor, ACO, PVF-greedy, sector, expanding-square planners
│   │   ├── env_spb.py       # Multi-UAV maritime search environment & sensor model
│   │   ├── tier_r.py        # Recorded-drifter evaluation harness (GLAD, LASER, GDP)
│   │   ├── tier_s.py        # Synthetic East China Sea evaluation harness
│   │   └── validation/      # Simulation-based calibration (SBC) helpers
│   └── peva_sim/            # Unchanged physics anchor planner utilities
├── configs/                 # Frozen pre-registered JSON plans (e1–e8, eood, erev)
├── scripts/
│   ├── e1_laser.py          # Locked LASER main benchmark (H1)
│   ├── e2e3_tier_s.py       # Tier S target count & delay studies (H2, H3)
│   ├── e3r.py               # Persistence-forecast degradation (E3-R)
│   ├── e4_transfer.py       # Gaussian transfer calibration check (H4)
│   ├── e568.py              # Heterogeneity (E5), particle budget (E6), robustness (E8)
│   ├── e_ood.py             # Cross-basin GDP pairs: Kuroshio Extension & Gulf Stream
│   ├── e_rev.py             # GLORYS12 (E3-G) and PVF-greedy diagnostics (E1-D)
│   ├── numbers_spb.py       # Generates LaTeX result macros (results/numbers/numbers_spb.tex)
│   ├── figs_spb.py          # Generates all manuscript result figures
│   └── verify_appendix_c.py # Reproduces Appendix C (drifter-reuse, B3-B2 ablation, ref posterior)
├── results/                 # Frozen run logs (runs.jsonl, setup.json, UNLOCK.json, summary.json)
│   ├── e1/                  # Locked LASER 800-scenario test set & UNLOCK.json
│   ├── e2e3/                # Tier S H2/H3 logs
│   ├── e3r/, e4/, e568/, e7/, eood/, erev/, m1–m3/, pilot/, power/, numbers/, figures/
└── tests/                   # Unit tests for nested belief and detection updates
```

## Installation

Python 3.10+ with NumPy and SciPy is required for verification, statistical summaries, and core belief simulation:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-sbsar.txt
```

## Reproducing Key Analyses and Appendix C

All summary tables, LaTeX macros, and Appendix C verification checks run directly from the included `results/` logs without downloading external ocean forcing files:

```bash
# 1. Reproduce Appendix C (drifter-reuse sensitivity, B2/B3/B4 single-factor sharing,
#    and two-target Gaussian positive-detection reference posterior validation)
PYTHONPATH=src python3 scripts/verify_appendix_c.py

# 2. Regenerate manuscript LaTeX macros (results/numbers/numbers_spb.tex)
PYTHONPATH=src python3 scripts/numbers_spb.py

# 3. Run unit tests
PYTHONPATH=src pytest tests/
```

## Public External Datasets

Raw oceanographic trajectory and forcing files are not redistributed here and are publicly available from their original archives:

- **GLAD surface drifters**: GRIIDC, `doi:10.7266/N7VD6WC8`
- **LASER surface drifters**: GRIIDC, `doi:10.7266/N7W0940J`
- **Global Drifter Program (hourly)**: NOAA NCEI, `doi:10.25921/x46c-3620`
- **Surface currents & winds (MULTIOBS / GLORYS12 / wind)**: Copernicus Marine Service (see `DATA.md` and manuscript references)

## License

MIT License (see `LICENSE`).
