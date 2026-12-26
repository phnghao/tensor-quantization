# Tensor Quantization: Outlier Sensitivity Analysis

**Numerical Analysis of Outlier Sensitivity in INT8 Weight-Only Quantization: Per-Tensor vs. Per-Channel on BERT-Tiny (SST-2)**

## Overview

This project investigates how outliers affect numerical errors in INT8 weight-only quantization, focusing on the differences between **Per-Tensor (PT)** and **Per-Channel (PC)** quantization.

Using a fine-tuned BERT-Tiny model on the SST-2 sentiment classification task, the experiments examine how a small number of extreme weight values can distort quantization scales and propagate numerical errors into otherwise unaffected channels.

The study compares FP32, FP16, symmetric INT8 Per-Tensor, clipped INT8 Per-Tensor, and symmetric INT8 Per-Channel quantization.

It also introduces controlled outlier injection experiments, counter-experiments, error decomposition, and paired bootstrap confidence intervals to investigate when and why Per-Channel quantization outperforms Per-Tensor quantization.


## Environment Setup

This project requires **Python 3.12** and uses [`uv`](https://docs.astral.sh/uv/) for dependency management.

### 1. Install uv

**Ubuntu / Linux / macOS**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Verify installation:

```bash
uv --version
```

### 2. Clone the Repository

```bash
git clone https://github.com/phnghao/tensor-quantization.git

cd tensor-quantization
```

### 3. Install Dependencies

```bash
uv sync
```

Verify the environment:

```bash
uv run python --version

uv run python -c "import torch, numpy, transformers, datasets; print('Environment OK')"
```

### Optional: Install with pip

If `uv` is unavailable:

```bash
python3.12 -m venv .venv
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

> `uv.lock` is the recommended source of truth for reproducible dependency installation. The pip fallback may not reproduce the environment as precisely.


## Data and Model Preparation

The experiments use a locally stored fine-tuned BERT-Tiny checkpoint and the SST-2 validation dataset.

These artifacts must be prepared once before running the experiments.

### 1. Download and Prepare Artifacts

```bash
uv run python scripts/prepare_artifacts.py
```

**Internet access is required for this step.**

The preparation script:

1. Downloads the BERT-Tiny base model.
2. Downloads the GLUE/SST-2 dataset.
3. Fine-tunes the model on the SST-2 training split.
4. Saves the fine-tuned checkpoint locally.
5. Prepares the validation dataset.
6. Generates SHA-256 checksums in `data/MANIFEST.json`.

### 2. Expected Artifacts

```text
data/
├── MANIFEST.json
├── README_data.md
├── checkpoints/
│   └── bert_tiny_sst2_clean/
└── sst2_validation.jsonl
```

### 3. Data Integrity

The model and dataset revisions are pinned to improve reproducibility.

| Artifact | Identifier |
|---|---|
| Model | `google/bert_uncased_L-2_H-128_A-2` |
| Model revision | `30b0a37ccaaa32f332884b96992754e246e48c5f` |
| Dataset | `nyu-mll/glue` |
| Dataset configuration | `sst2` |
| Dataset revision | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` |

> **Note:** Internet access is only required for artifact preparation. All experiments can run offline after the artifacts have been prepared successfully.


## Running Experiments

After completing environment setup and artifact preparation, execute the full experiment pipeline.

### Ubuntu / Linux

```bash
uv run python scripts/run_all.py --config config.yaml
```

Alternatively:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

uv run python scripts/run_all.py --config config.yaml
```

### Windows (PowerShell)

```powershell
uv run python scripts/run_all.py --config config.yaml
```

Alternatively:

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
$env:HF_DATASETS_OFFLINE="1"

uv run python scripts/run_all.py --config config.yaml
```

**Expected execution time:** Approximately 152 seconds on the reference CPU environment. Actual runtime depends on hardware and system load.

## Testing and Quality Checks

The project uses **Ruff** for code quality checks and **pytest** for automated testing.

### 1. Run Ruff

Check code style and potential issues:

```bash
uv run ruff check .
```

Automatically fix supported issues:

```bash
uv run ruff check --fix .
```

### 2. Run Tests

```bash
uv run pytest -q
```

### 3. Verify Experiment Outputs

After running the pipeline, check the generated results:

```text
results/
├── ket_qua.csv
├── run_meta.json
├── config_used.yaml
├── injection_log.json
├── fp32_metrics.json
├── fp32_stability.json
├── fp16_metrics.json
├── tables/
│   ├── pt_vs_pc_on_outliers.csv
│   ├── cx2_spread_rows.csv
│   ├── cx3_same_column.csv
│   └── bootstrap_pc_vs_pt.csv
└── figures/
```

The main result files are:

| File | Description |
|---|---|
| `ket_qua.csv` | Summary of all experimental results |
| `run_meta.json` | Runtime and environment metadata |
| `injection_log.json` | Verified outlier coordinates and magnitudes |
| `fp32_metrics.json` | FP32 baseline metrics |
| `fp16_metrics.json` | FP16 evaluation metrics |
| `tables/` | Detailed experimental results |
| `figures/` | Generated plots and visualizations |


## Experimental Results

The following table summarizes the main findings.

| Experiment | Metric | Result |
|---|---|---:|
| FP32 Baseline | Accuracy | 0.824541 |
| FP32 Baseline | F1-score | 0.823936 |
| FP32 Baseline | Validation Loss | 0.451072 |
| FP16 Weight-Only | Weight MSE | 3.157 × 10⁻¹⁰ |
| FP16 Weight-Only | Storage relative to FP32 | 50.17% |
| Clean-Channel Isolation | Median PT/PC MSE ratio | 13,775.92× |
| PT Dead-Zone Analysis | Log-log MSE slope | 1.9889 |
| PT Dead-Zone Analysis | Dead-zone fraction (κ = 100) | 99.30% |
| PT-Clip | Clipping error contribution | 99.9998% |
| CX2 (L0) | PT/PC median ratio | 4.02× |
| CX2 (L1) | PT/PC median ratio | 1.00× |
| CX3 (L0) | dim=1 improvement over dim=0 | 2.13× |
| CX3 (L1) | dim=1 improvement over dim=0 | 109.11× |

### Key Observations

- **Per-Channel quantization** significantly reduces numerical errors on unaffected channels compared with Per-Tensor quantization.
- **Outlier distribution matters:** When outliers spread across all output channels, the advantage of Per-Channel quantization can disappear.
- **Clipping introduces additional errors:** PT-Clip preserves classification accuracy but its reconstruction error is dominated by clipping.
- **Quantization does not guarantee faster inference:** The experiments use fake quantization with FP32 computation, not optimized INT8 inference kernels.

## References

- [BERT-Tiny – Google](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2)
- [GLUE / SST-2 Dataset](https://huggingface.co/datasets/nyu-mll/glue)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [uv Documentation](https://docs.astral.sh/uv/)