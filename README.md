# Closing the Loop: Co-Evolving EM for Irregular Time Series Generation in Lifted Representations

[![NeurIPS 2026](https://img.shields.io/badge/Conference-NeurIPS%202026-blue)]()
[![Web App](https://img.shields.io/badge/Web%20App-Live-green)](https://imageni2r.vercel.app/closing-the-loop)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)]()

## PSLR: Posterior Sampling for Lifted Representations

### [Project Website](https://imageni2r.vercel.app/closing-the-loop)

**PSLR** (Posterior Sampling for Lifted Representations) is a closed-loop framework that generates **regular time series from irregularly-sampled, corrupted data**. Instead of the standard open-loop recipe — impute once, freeze the completions, train a generator — PSLR closes the imputer–generator loop with a **co-evolving Monte Carlo EM** algorithm: each E-step samples missing values from the posterior of the current diffusion generator, and each M-step retrains the generator on these completions with standard unconditional training. It achieves **state-of-the-art generative performance** across ten datasets and four corruption regimes.

![Model Architecture](visuals/model_architecture.png)

## Overview

Regular time-series generation from irregular data is typically reduced to one-shot imputation: complete each partial sequence once, freeze the completions, and train a generator on the resulting surrogate dataset. This open-loop strategy is structurally flawed — point imputers collapse ambiguous missing regions to conditional averages, while stochastic imputers become stale as the generator evolves. The binding constraint is **iteration, not imputer design**. We close the loop with a co-evolving Monte Carlo EM framework: E-steps sample missing values from the posterior of the current generator, and M-steps retrain the generator on these completions, preserving unconditional generator training. Since our diffusion prior operates in a lifted 2D representation while observations live in time-series space, we introduce **Posterior Sampling for Lifted Representations (PSLR)**, which enforces operator-consistent conditioning, uncertainty preservation, and manifold consistency during the E-step.

## Installation

### Prerequisites

- Python 3.11 (TensorFlow 2.15, used by the predictive-score metric, does not support 3.12+)
- CUDA-capable GPU (recommended)

### Setup

Download and set up the repository:

```bash
git clone https://github.com/azencot-group/PSLR.git
cd PSLR
conda create -n PSLR python=3.11
conda activate PSLR
pip install -r requirements.txt
```

### Data

**Important**: You need to download all datasets from the provided Google Drive link and place them in the `data` folder.

1. Download all datasets from: [Google Drive Data Folder](https://drive.google.com/drive/folders/1fGGs6E5zlHxHiqqpGuQSESyEOt5GZpwg?usp=sharing)

2. Extract and place all files in the `data/` directory:
   ```
   data/
   ├── electricity.csv
   ├── energy.csv
   ├── ETTh1.csv
   ├── ETTh2.csv
   ├── ETTm1.csv
   ├── ETTm2.csv
   ├── stock.csv
   ├── weather.csv
   ├── mujoco_irregular.pt
   ├── mujoco_regular.pt
   └── mujoco.pt
   ```

## Usage

The repository has two entry points:

- **`run_co_evolving_em.py`** — discrete corruption regimes: timestamp-level missingness (the standard benchmark), contiguous block gaps, and per-cell asynchronous-channel missingness.
- **`run_co_evolving_em_continuous.py`** — continuous-time irregular sampling, where each channel is observed on its own fractional time grid.

### Quick Start

Run the standard benchmark (timestamp-level missingness) with default configuration:

```bash
python run_co_evolving_em.py --config ./configs/seq_len_24/stock.yaml --missing_rate 0.7 --corruption_type missing_observation --missing_type fix_missing_rates
```

### Corruption Regimes

#### 1. Timestamp-level missingness (standard benchmark)

A fixed fraction of timesteps is dropped at random; all features at a dropped timestep go missing together.

```bash
python run_co_evolving_em.py --config ./configs/seq_len_24/etth1.yaml --missing_rate 0.7 --corruption_type missing_observation --missing_type fix_missing_rates
```

#### 2. Block-structured missingness

A contiguous block of observations is removed from each window (`block_start`, `block_end`, or `block_random`).

```bash
python run_co_evolving_em.py --config ./configs/seq_len_24/etth1.yaml --missing_rate 0.5 --corruption_type missing_observation --missing_type block_end
```

#### 3. Per-cell (asynchronous-channel) missingness

Each (timestep, feature) entry is dropped independently, so channels fail asynchronously.

```bash
python run_co_evolving_em.py --config ./configs/seq_len_24/etth1.yaml --missing_rate 0.5 --corruption_type missing_observation --missing_type cell_random
```

#### 4. Continuous-time irregular sampling

Each sample is observed at real-valued timestamps drawn on its own fractional grid (observation density `--n_obs_ratio`).

```bash
python run_co_evolving_em_continuous.py --config ./configs/seq_len_24/etth1.yaml --corruption_type continuous --n_obs_ratio 0.5 --t_distribution uniform --interp_kernel linear --missing_rate 0.0 --init_method kalman
```

### Sequence Lengths

The project supports three sequence lengths with pre-configured settings:

```bash
python run_co_evolving_em.py --config ./configs/seq_len_24/[dataset_name].yaml ...
python run_co_evolving_em.py --config ./configs/seq_len_96/[dataset_name].yaml ...
python run_co_evolving_em.py --config ./configs/seq_len_768/[dataset_name].yaml ...
```

### Available Datasets

- `electricity` - Electricity consuming clients data
- `energy` - Energy consumption data
- `etth1`, `etth2` - Electricity Transformer Temperature (Hourly)
- `ettm1`, `ettm2` - Electricity Transformer Temperature (15-minute)
- `weather` - Weather measurements
- `stock` - Stock price data
- `sine` - Synthetic sine wave data (generated on the fly, no file needed)
- `mujoco` - Physics simulation data

### Important Parameters

- `--missing_rate`: Proportion of missing data to simulate (0.3 / 0.5 / 0.7 in the paper)
- `--missing_type`: Corruption pattern — `fix_missing_rates`, `block_start`, `block_end`, `block_random`, `cell_random`
- `--em_iters`: Number of co-evolving EM iterations
- `--init_method`: EM initialization — `stl` (iterative STL decomposition), `kalman`, `linear`, or `random`
- `--n_obs_ratio`: Observation density for the continuous-time regime
- `--recon_cache_dir`: Directory for caching E-step reconstructions between M-steps
- `--wandb true`: Enable Weights & Biases logging (with optional `--tags ...`)
- `--save_models_root`: Root directory for checkpoints (default `./saved_models`)

## Configuration Files

Configuration files are organized by sequence length:

```
configs/
├── seq_len_24/    # Short sequences
├── seq_len_96/    # Medium sequences
└── seq_len_768/   # Long sequences
```

Each contains dataset-specific YAML files with optimized hyperparameters.

## Example Configuration

```yaml
# configs/seq_len_24/etth1.yaml
epochs: 1000
batch_size: 128
first_epoch: 30
learning_rate: 0.0001
weight_decay: 0.00001
dataset: ETTh1
seq_len: 24
delay: 3
embedding: 8
img_resolution: 8
attn_resolution: [8, 4, 2]
input_channels: 7
unet_channels: 128
ch_mult: [1,2,2,2]
diffusion_steps: 18
ema: true
ema_warmup: 100
logging_iter: 10
```

## Results

Models are automatically saved when achieving best discriminative scores. Checkpoints include:

- Model weights (diffusion model)
- Optimizer states
- EMA weights (if enabled)
- Evaluation scores
- Training arguments

Saved models location: `./saved_models/{method}/{corruption_type}/{missing_type}/{dataset}/seq_len_{length}/missing_{rate}/` (only the best checkpoint is kept). Pass `--save_models_root ""` to disable saving.

Note: the discriminative score is computed at every evaluation; the predictive, FID and correlation scores are computed only when a new best checkpoint is saved, so they are not reported when saving is disabled.

## Weights & Biases Integration

To use W&B logging:

1. Set the `WANDB_API_KEY` environment variable (or run `wandb login`)
2. Run with `--wandb true`

## Dependencies

- `torch==2.7.1`
- `numpy>=1.24.3,<2`
- `scipy>=1.11.2`
- `scikit-learn>=1.3.0`
- `statsmodels>=0.14.0`
- `tensorflow==2.15.1` (predictive-score metric)
- `omegaconf>=2.3.0`
- `PyYAML>=6.0`
- `Pillow>=10.0.0`
- `matplotlib>=3.7`
- `tqdm>=4.66.1`
- `wandb` (optional logging)

## Project Structure

```
├── configs/                            # Configuration files by sequence length
├── data/                               # Dataset files (download required)
├── metrics/                            # Evaluation metrics implementation
├── models/                             # Model architectures (EDM diffusion, lifting transforms)
├── utils/                              # Utility functions, data loading, and loggers
├── obs_operators.py                    # Observation operators for the corruption regimes
├── run_co_evolving_em.py               # Main training script (discrete corruptions)
├── run_co_evolving_em_continuous.py    # Training script (continuous-time sampling)
└── requirements.txt                    # Python dependencies
```

## BibTeX

```bibtex
@article{fadlon2026closingtheloop,
  title={Closing the Loop: Co-Evolving EM for Irregular Time Series Generation in Lifted Representations},
  author={Fadlon, Gal and Arbiv, Idan and Azencot, Omri},
  journal={Advances in Neural Information Processing Systems},
  volume={TODO},
  pages={TODO},
  year={2026}
}
```
