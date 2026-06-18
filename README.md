# An Intercomparison of Generative Machine Learning Methods for Downscaling Precipitation

> **Paper:** Rampal et al. (2026) — *An intercomparison of generative machine learning methods for downscaling precipitation*
>
> **Target variable:** Daily precipitation [mm/day] over New Zealand, 168×168 grid at ~12 km resolution  
> **Training data:** CCAM dynamical downscaling of ACCESS-CM2 (1960–2096; validation 2097–2099)  
> **Evaluation:** 4 withheld GCMs — EC-Earth3, NorESM2-MM, AWI-CM-1-1-MR, CNRM-CM6-1
We recommend checking out: This repository provides the training and testing datasets for CORDEX-ML-Bench. For detailed information on data loading, model training, and evaluation strategies, visit: 📦 [WCRP-CORDEX/ml-benchmark. ](https://github.com/WCRP-CORDEX/ml-benchmark)
---

## Table of Contents

1. [Models and Folder Mapping](#1-models-and-folder-mapping)
2. [Repository Layout](#2-repository-layout)
3. [Training Data](#3-training-data)
4. [Model Checkpoints](#4-model-checkpoints)
5. [Running Inference](#5-running-inference)
   - [Multi-GCM inference (full evaluation)](#multi-gcm-inference-full-evaluation)
   - [Step-sweep inference (solver sensitivity)](#step-sweep-inference-solver-sensitivity)
6. [Step-Sweep Results](#6-step-sweep-results)
7. [Figures and Analysis](#7-figures-and-analysis)
8. [Environment](#8-environment)

---

## 1. Models and Folder Mapping

The paper evaluates 8 models. The table below maps each paper model name to its source folder
and the key training script.

| Paper name | Framework | Config | Folder | Training script |
|---|---|---|---|---|
| **U-Net** | Deterministic CNN | Direct / N/A | `DeltaDDPM/` | Trained as the backbone alongside each generative model; uses `DeltaDDPM/src/models.py` |
| **ResGAN-v1** | Conditional GAN | Residual / Latent | `NIWA-REMS/` | Loaded as a pre-trained SavedModel (Rampal 2024/2025) |
| **ResGAN-v2** | Conditional GAN | Residual / Latent | `ResGAN/` | `ResGAN/train_gan.py` |
| **DDPM** | Diffusion (DDPM) | Direct / Gaussian | `DeltaDDPM/` | `DeltaDDPM/non_residual_DDPM.py` |
| **ResDDPM** | Diffusion (DDPM) | Residual / Gaussian | `DeltaDDPM/` | `DeltaDDPM/standard_residual_diffusion.py` |
| **RCMFlow** | Flow Matching | Direct / Gaussian | `DeltaDDPM/` | `DeltaDDPM/flow_matching_non_residual.py` |
| **RCM-tFlow** | Flow Matching | Direct / Student-*t* | `DeltaDDPM/` | `DeltaDDPM/flow_matching_non_residual_heavy_tails.py` |
| **Res-tFM** | Flow Matching | Residual / Student-*t* | `DeltaDDPM/` | `DeltaDDPM/flow_matching_heavy_tails.py` |

**Residual models** (ResGAN-v1, ResGAN-v2, ResDDPM, Res-tFM) first run a deterministic U-Net to
produce a conditional mean, then the generative model predicts the residual correction.
**Direct models** (DDPM, RCMFlow, RCM-tFlow) predict the full high-resolution field in one pass.

> **Note — DeltaGAN folder:** `DeltaGAN/` is an older precursor GAN from a different project
> (`CORDEX_ML_TF`). It is retained for reference but is **not** one of the eight models
> evaluated in the paper.

---

## 2. Repository Layout

```
.
├── NIWA-REMS/                      ← ResGAN-v1 (pre-trained NIWA operational model)
│   ├── inference_multi_gcm.py      ← Multi-GCM inference (historical + future)
│   ├── inference_step_sweep.py     ← Step-sweep wrapper (outputs steps001 single-pass)
│   ├── submit_multi_gcm.sh         ← PBS job: multi-GCM inference
│   ├── submit_step_sweep.sh        ← PBS job: step sweep
│   ├── model_weights/              ← Pre-trained weights (SavedModel format)
│   └── src/                        ← gan.py, layers.py, models.py
│
├── ResGAN/                         ← ResGAN-v2
│   ├── train_gan.py                ← Training entry point
│   ├── resume_train_gan.py         ← Resume training from checkpoint
│   ├── inference_gan.py            ← Inference on validation set
│   ├── inference_multi_gcm.py      ← Multi-GCM inference (historical + future)
│   ├── inference_step_sweep.py     ← Step-sweep wrapper (outputs steps001 single-pass)
│   ├── submit_gcm_inference.sh     ← PBS job: multi-GCM inference
│   ├── submit_step_sweep.sh        ← PBS job: step sweep
│   ├── smoke_test.py               ← Quick sanity check
│   ├── layers.py / gan.py          ← GAN losses (WGAN-GP + intensity constraint)
│   ├── src/                        ← models.py (UNet/generator/discriminator)
│   └── logs/                       ← Training and inference PBS logs
│
├── DeltaDDPM/                      ← All diffusion and flow matching models
│   │                                 (DDPM, ResDDPM, RCMFlow, RCM-tFlow, Res-tFM)
│   ├── standard_residual_diffusion.py          ← ResDDPM training
│   ├── non_residual_DDPM.py                    ← DDPM training
│   ├── flow_matching.py                        ← Residual flow matching (Gaussian)
│   ├── flow_matching_heavy_tails.py            ← Res-tFM training (Student-t residual)
│   ├── flow_matching_non_residual.py           ← RCMFlow training (Gaussian direct)
│   ├── flow_matching_non_residual_heavy_tails.py ← RCM-tFlow training (Student-t direct)
│   ├── heavy_tailed_diffusion.py               ← t-EDM / heavy-tailed diffusion (dev)
│   ├── model_inference_flow_single.py          ← Single-model inference utility
│   ├── dm_config.json                          ← Main config (DDPM + flow matching)
│   ├── src/                        ← Shared source modules
│   │   ├── dm.py                   ← Diffusion schedules, DDIM sampler, EMA
│   │   ├── models_dm.py            ← U-Net architectures for diffusion/flow
│   │   ├── models.py               ← Shared UNet/generator architectures
│   │   ├── layers.py               ← Custom Keras layers (FiLM, CBAM, self-attention)
│   │   ├── gan.py                  ← Shared GAN utilities
│   │   ├── process_input_training_data.py ← Data loading and normalisation
│   │   ├── post_process_funcs.py   ← De-normalisation, post-processing
│   │   └── analyse_experiments_src.py ← Metric computation (LHD, RALSD, etc.)
│   ├── inference/
│   │   └── inference.py            ← Single-model inference (flow matching variant)
│   ├── generate_predictions/       ← ★ Primary inference and analysis hub
│   │   ├── inference_multi_gcm.py  ← Multi-GCM inference for all DeltaDDPM models
│   │   ├── inference_step_sweep.py ← Step-sweep for all DeltaDDPM/flow models
│   │   ├── submit_gcm_inference.sh ← PBS job: multi-GCM inference
│   │   ├── submit_steoo_sweep.sh   ← PBS job: step sweep
│   │   ├── analysis_figures.py     ← Figure generation from cached results
│   │   ├── model_intercomparison.ipynb    ← Main model intercomparison notebook
│   │   ├── model_intercomparison_v2.ipynb ← Updated intercomparison
│   │   ├── euler_vs_ab2pc_solver_comparison.ipynb ← ODE solver comparison
│   │   ├── step_sweep_results/     ← ★ Folder for outputs (not contained in this repository)
│   │   └── logs/                   ← PBS output logs
│   └── logs/ / __logs__/           ← Training PBS logs
│
│
├── models/                         ← Saved model checkpoints (see Section 4)
│
├── Figures/                        ← Paper figure outputs and analysis notebooks
│   ├── fig2_case_study.ipynb
│   ├── fig6_climatology.ipynb
│   ├── fig7_climate_change_signal.ipynb
│   ├── Figure1_euler_vs_ab2pc_solver_comparison_v2.ipynb
│   ├── clim_scores/                ← Climatological skill scores per GCM (CSV)
│   ├── results_lhd_scores/         ← LHD and RALSD scores per GCM (CSV)
│   ├── fig_solver_comparison_*.pdf ← Solver comparison figures (paper supplement)
│   └── multi_gcm_metrics_table.tex ← LaTeX table of evaluation metrics
│
├── normalization/                  ← Pre-computed normalisation statistics (not shown)
│
├── compare_cc_signal.py            ← Compare climate-change signals across models
├── create_figures.py               ← Generate paper figures
├── climate_change_signal_testing.ipynb
├── training_script.py              ← Top-level DeltaDDPM training runner
└── run_model_infernece.py          ← Top-level inference runner
```

---

## 3. Training Data

All data is read from the shared ESI filesystem. **Do not modify these files.**
The predictor fields can be found here: https://zenodo.org/records/13755688. Alternatively, one can use the CORDEX-ML-Bench dataset for training (where the predictor fields could replace these outputs). https://zenodo.org/records/20345249.
This repository provides the training and testing datasets for CORDEX-ML-Bench. For detailed information on data loading, model training, and evaluation strategies, visit: 📦 WCRP-CORDEX/ml-benchmark. 

| Dataset | Path |
|---|---|
| Predictor fields (hist + SSP3-7.0) | `e.g., predictor_fields_hist_ssp370_merged_updated.nc` |
| Target fields (hist + SSP3-7.0) | ` target_fields_hist_ssp370_concat.nc` |
| Static fields (topography) | ` ERA5_eval_ccam_12km.198110_NZ_Invariant.nc` |
| Normalisation — spatial means | ` all_gcm_spatial_means.nc` |
| Normalisation — spatial stds | ` all_gcm_spatial_stds.nc` |

**Predictor variables:** `u_500`, `u_850`, `v_500`, `v_850`, `t_500`, `t_850`, `q_500`, `q_850`
(8 channels; re-gridded to 1.5° / ~130 km, 21×21 grid)

**Target variable:** `pr` (daily precipitation, log-normalised: `z = log(pr·86400 + 1)`)

**Domain:** New Zealand, 168×168 grid at ~12 km resolution (165°E–184°W, 33°S–51°S)

**Perfect model framework:** Coarse-resolution CCAM fields are used as predictors, not raw GCM output.
This isolates algorithmic skill from GCM–RCM discrepancies.

---

## 4. Model Checkpoints

All checkpoints are stored under `models/`. Each subdirectory contains a `config_info.json`
with the exact hyperparameters used for training.

| Checkpoint directory | Paper model | Noise prior |
|---|---|---|
| `StandardDDPM_1000-0.0001-0.02_pr_NZ_orogorog/` | **ResDDPM** | Gaussian |
| `SingleStageDDPM_Linear_1000-0.0001-0.02_pr_NZ_orogorog/` | **DDPM** | Gaussian |
| `ResidualFlowMatching_pr_NZ_orogorog/` | (Gaussian residual FM — dev) | Gaussian |
| `ResidualFlowMatching_pr_NZ_orogorog_df5.0/` | **Res-tFM** | Student-*t* (df=5) |
| `SingleStageFlow_pr_NZ_orogorog_non_residual/` | **RCMFlow** | Gaussian |
| `SingleStageFlow_pr_NZ_orogorog_df5.0_heavytails/` | **RCM-tFlow** | Student-*t* (df=5) |
| `ResidualGAN_pr_NZ_orogorog_intensity/` | **ResGAN-v2** | Latent |
| `ResidualGAN_v2_pr_NZ_orogorog_improved/` | ResGAN-v2 variant | Latent |
| `NIWA-REMS/model_weights/` | **ResGAN-v1** | Latent |

Checkpoint file conventions:
- Diffusion / flow matching: `ema_flow_net_epoch<N>.weights.h5` or `ema_generator_epoch_<N>.h5`
- GAN: `discriminator_epoch<N>.weights.h5` + matching generator weights
- NIWA-REMS: TensorFlow SavedModel format, loaded via `tf.keras.models.load_model()`

**EMA:** All diffusion and flow matching models use exponential moving average (EMA, decay=0.999)
of weights during training; EMA weights are used exclusively at inference.

---

## 5. Running Inference

All inference is run on NIWA's ESI HPC (PBS scheduler) using the `tf25` conda environment.

### Multi-GCM inference (full evaluation)

Produces 5-member ensemble predictions for historical (1985–2014) and future (2070–2099) periods
across all evaluation GCMs. **Outputs are written to `gcm_inference_outputs/` and are NOT
committed to the repository** due to file size.

| Model | Script | PBS script | Output directory |
|---|---|---|---|
| **ResGAN-v1** | `NIWA-REMS/inference_multi_gcm.py` | `NIWA-REMS/submit_multi_gcm.sh` | `gcm_inference_outputs/NIWA-REMS/` |
| **ResGAN-v2** | `ResGAN/inference_multi_gcm.py` | `ResGAN/submit_gcm_inference.sh` | `ResGAN/gcm_outputs/` |
| **DDPM / ResDDPM / RCMFlow / RCM-tFlow / Res-tFM** | `DeltaDDPM/generate_predictions/inference_multi_gcm.py` | `DeltaDDPM/generate_predictions/submit_gcm_inference.sh` | `gcm_inference_outputs_50/DeltaDDPM/` |

**Key arguments** (DeltaDDPM multi-GCM script):

```bash
python DeltaDDPM/generate_predictions/inference_multi_gcm.py \
    --n_members 5 \
    --n_steps 25 \       # ODE/DDIM steps; 25 used in paper
    --batch_size 64
```

**Solvers used at inference:**
- Flow matching models (RCMFlow, RCM-tFlow, Res-tFM): AB2 predictor-corrector (AB2-PC)
- DDPM models (DDPM, ResDDPM): DDIM deterministic sampler
- GAN models (ResGAN-v1, ResGAN-v2): single-pass generator (no iterative steps)

### Step-sweep inference (solver sensitivity)

Sweeps over ODE/DDIM step counts {5, 10, 25, 50, 100} and solvers (Euler vs AB2-PC for flow
matching; DDIM for diffusion) to assess sensitivity to the number of integration steps.
Results support Supplementary Figure S3 in the paper.

**All step-sweep outputs from all models are collected in one directory:**

```
DeltaDDPM/generate_predictions/step_sweep_results/
```

Each model runs its own step-sweep script, but all write to the shared directory above:

| Model | Script | PBS script |
|---|---|---|
| **ResGAN-v1** | `NIWA-REMS/inference_step_sweep.py` | `NIWA-REMS/submit_step_sweep.sh` |
| **ResGAN-v2** | `ResGAN/inference_step_sweep.py` | `ResGAN/submit_step_sweep.sh` |
| **DDPM / ResDDPM / RCMFlow / RCM-tFlow / Res-tFM** | `DeltaDDPM/generate_predictions/inference_step_sweep.py` | `DeltaDDPM/generate_predictions/submit_steoo_sweep.sh` |

**Key arguments** (DeltaDDPM step-sweep script):

```bash
python DeltaDDPM/generate_predictions/inference_step_sweep.py \
    --n_days 365 \       # number of validation days to predict
    --n_members 10 \     # ensemble members per configuration
    --batch_size 32
```

---

## 6. Step-Sweep Results

`DeltaDDPM/generate_predictions/step_sweep_results/` is the single committed output directory
containing all step-sweep NetCDF files. These are used for solver and step-count sensitivity
figures in the paper (Supplementary Figure S3).

### File naming convention

```
step_sweep_<ModelName>_steps<NNN>_<solver>.nc
```

- `<NNN>` — zero-padded step count (e.g. `005`, `010`, `025`, `050`, `100`)
- `<solver>` — `euler`, `ab2pc`, or `ddim`

### Files present

| Model (paper name) | Solvers | Steps |
|---|---|---|
| `NIWA-REMS` (ResGAN-v1) | single-pass | `001` |
| `ResGAN` (ResGAN-v2) | single-pass | `001` |
| `StandardDDPM` (ResDDPM) | `ddim` | 5, 10, 25, 50, 100 |
| `SingleStageDDPM_Linear` (DDPM) | `ddim` | 5, 10, 25, 50, 100 |
| `ResidualFlowMatching` (Gaussian residual FM) | `euler`, `ab2pc` | 5, 10, 25, 50, 100 |
| `ResidualFlowMatching_df5` (Res-tFM) | `euler`, `ab2pc` | 5, 10, 25, 50, 100 |
| `SingleStageFlow_Gaussian` (RCMFlow) | `euler`, `ab2pc` | 5, 10, 25, 50, 100 |
| `SingleStageFlow_tFlow` (RCM-tFlow) | `euler`, `ab2pc` | 5, 10, 25, 50, 100 |

### NetCDF contents

Each file has dimensions `(time, member, lat, lon)`:

| Variable | Description |
|---|---|
| `pr` | Predicted precipitation [mm/day] |
| `pr_true` | Ground-truth CCAM precipitation [mm/day] *(where saved)* |

Global attributes include `n_ode_steps`, `solver`, `model`, and `generated` (ISO timestamp).

### Summary CSV

`step_sweep_results/step_sweep_summary.csv` — one row per (model, step count, solver) with
columns `n_steps`, `solver`, `ens_spread`, `elapsed_s`, `out_path`.

### Analysis notebooks

- `DeltaDDPM/generate_predictions/step_sweep_results/euler_vs_ab2pc_solver_comparison.ipynb`
  — compares Euler vs AB2-PC trajectories and metrics across step counts
- `DeltaDDPM/generate_predictions/step_sweep_results/model_intercomparison.ipynb`
  — full model intercomparison including step-sweep sensitivity

Rendered solver-comparison figures are saved to `Figures/`:
```
Figures/fig_solver_comparison_<ModelName>_2col.pdf
```

---

## 7. Figures and Analysis

The `Figures/` directory contains notebooks and scripts that produce all paper figures,
reading from `Figures/clim_scores/` and `Figures/results_lhd_scores/` (pre-computed CSVs).

| Notebook / script | Paper figure | Description |
|---|---|---|
| `Figures/fig2_case_study.ipynb` | Fig. 2 | Case study — single event comparison |
| `Figures/fig6_climatology.ipynb` | Fig. 6 | Seasonal climatology maps |
| `Figures/fig7_climate_change_signal.ipynb` | Fig. 7 | Climate change signal (DJF, Rx1Day) |
| `Figures/Figure1_euler_vs_ab2pc_solver_comparison_v2.ipynb` | Fig. 1 / Supp. | Solver comparison |
| `DeltaDDPM/generate_predictions/model_intercomparison.ipynb` | Multiple | Main intercomparison metrics (LHD, RALSD, climatology) |
| `DeltaDDPM/generate_predictions/euler_vs_ab2pc_solver_comparison.ipynb` | Supp. S3 | Step-sweep and solver sensitivity |
| `compare_cc_signal.py` | Fig. 7 | Climate-change signal comparison across all models |
| `create_figures.py` | Multiple | Top-level figure generation script |

### Pre-computed scores

`Figures/clim_scores/clim_scores_<GCM>_<period>.csv` — seasonal precipitation, Rx1Day, CDD
metrics for each model × GCM × period.

`Figures/results_lhd_scores/<GCM>_<period>_skill_score_ralsd_lhd.csv` — LHD and RALSD scores.

Available GCMs: `ACCESS-CM2`, `EC-Earth3`, `NorESM2-MM`, `AWI-CM-1-1-MR`, `CNRM-CM6-1`  
Periods: `hist` (1985–2014), `future` (2070–2099)

### Evaluation metrics

| Metric | Abbrev. | Description |
|---|---|---|
| Seasonal mean precipitation | DJF / JJA | Climatological mean [mm/day] |
| Annual maximum 1-day precipitation | Rx1Day | Wet extremes |
| Consecutive dry days | CDD | Dry extremes |
| Logarithmic histogram distance | LHD (dB) | Precipitation intensity distribution |
| Radially averaged log spectral distance | RALSD (dB) | Spatial power spectral density |
| Climate change signal | ΔDJFmean, ΔRx1Day | % change historical → end-of-century |

---

## 8. Environment

All scripts run in the `tf25` conda environment on NIWA's ESI HPC (A100 GPUs).

```bash
# Activate environment
conda activate tf25

# Or use the full path used in PBS scripts
/home/rampaln/.conda/envs/tf25/bin/python <script>
```

PBS jobs request: `1×A100 GPU, 10 CPUs, 120 GB RAM, a100q queue`.

Key packages: TensorFlow 2.x, NumPy, xarray, pandas, tqdm, Dask.
