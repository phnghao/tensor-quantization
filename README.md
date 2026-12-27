# Tensor Quantization: Outlier Sensitivity Analysis

**Numerical Analysis of Outlier Sensitivity in INT8 Weight-Only Quantization: Per-Tensor vs. Per-Channel on BERT-Tiny (SST-2)**

## Project Information

| Item | Description |
|---|---|
| Project Code | A2 |
| Project Name | Tensor Quantization: Outlier Sensitivity Analysis |
| Model | BERT-Tiny |
| Dataset | GLUE / SST-2 |
| Programming Language | Python 3.12 |
| Execution Environment | CPU |
| Dependency Manager | uv |

## Overview

This project investigates how outliers affect numerical errors in INT8 weight-only quantization, focusing on the differences between **Per-Tensor (PT)** and **Per-Channel (PC)** quantization.

Using a fine-tuned BERT-Tiny model on the SST-2 sentiment classification task, the experiments examine how a small number of extreme weight values can distort quantization scales and propagate numerical errors into otherwise unaffected channels.

The study compares FP32, FP16, symmetric INT8 Per-Tensor, clipped INT8 Per-Tensor, and symmetric INT8 Per-Channel quantization.

It also introduces controlled outlier injection experiments, counter-experiments, error decomposition, and paired bootstrap confidence intervals to investigate when and why Per-Channel quantization outperforms Per-Tensor quantization.

## Team Members and Responsibilities

The project is developed by three members, with responsibilities divided into three main areas.

| Member | Student ID | Main Responsibility |
|---|---|---|
| Võ Đoàn Nguyên Lộc | 23110098 | Data preparation, model infrastructure, tensor statistics, FP32 baseline, and FP16 quantization |
| Phạm Ngọc Hào | 23110146 | Outlier generation, INT8 Per-Tensor quantization, clipping, error analysis, benchmarking, and experiment pipeline |
| Hà Văn Lộc | 23110179 | INT8 Per-Channel quantization, channel-wise error analysis, CX2/CX3 counter-experiments, bootstrap analysis, and visualizations |

### Work Distribution

**1. Data and Model Infrastructure — Võ Đoàn Nguyên Lộc**

- Prepare the fine-tuned BERT-Tiny checkpoint and SST-2 dataset artifacts.
- Generate SHA-256 checksums and document data sources.
- Implement model loading, dataset loading, and tensor statistics.
- Establish FP32 baseline measurements and FP16 quantization.
- Ensure prepared artifacts can be reused offline.

**2. Outlier Generation and Per-Tensor Quantization — Phạm Ngọc Hào**

- Implement outlier generation patterns: `single`, `row_concentrated`, `spread_rows`, and `same_column`.
- Implement symmetric INT8 Per-Tensor quantization and clipping.
- Analyze quantization errors, including clipping and rounding errors.
- Measure storage size and CPU inference latency.
- Integrate the experiments into the main execution pipeline.

**3. Per-Channel Quantization and Statistical Analysis — Hà Văn Lộc**

- Implement INT8 Per-Channel quantization along `dim=0` and the alternative `dim=1`.
- Analyze errors at channel and layer levels.
- Implement CX2 and CX3 counter-experiments.
- Perform paired bootstrap analysis to estimate confidence intervals.
- Generate visualizations and summarize experimental findings.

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

## Libraries and Versions

The project uses the following libraries for numerical computation, model handling, data processing, visualization, and testing.

| Library | Locked Version | Purpose |
|---|---:|---|
| Python | 3.12 | Main programming language |
| PyTorch | 2.15.0+cpu | Tensor operations, model evaluation, and quantization experiments |
| NumPy | 2.5.5 | Numerical computation and error analysis |
| Transformers | 5.27.1 | Loading and evaluating BERT-Tiny |
| Datasets | 5.2.0 | Loading the GLUE / SST-2 dataset |
| Accelerate | 1.16.0 | Supporting model preparation and fine-tuning |
| Pandas | 3.1.2 | Processing and exporting experimental results |
| Matplotlib | 3.11.2 | Generating experimental visualizations |
| Pydantic | 2.14.4 | Configuration and data validation |
| PyYAML | 6.0.4 | Reading YAML configuration files |
| Hugging Face Hub | 2.7.0 | Downloading and managing model artifacts |
| Rich | 15.0.0 | Terminal output and experiment reporting |
| pytest | 9.2.0 | Automated testing |
| Ruff | 0.17.7 | Code linting and quality checks |

> Versions are based on the project's `uv.lock` file. PyTorch uses the CPU build on Linux and Windows. The lockfile is used to reproduce the resolved environment.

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

Alternatively, explicitly enable offline mode:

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

The pipeline executes three experimental stages:

| Stage | Description |
|---|---|
| M1 | FP32/FP16 baselines and clean tensor statistics |
| M2 | Outlier injection, Per-Tensor quantization, clipping, and error decomposition |
| M3 | Per-Channel quantization, CX2/CX3 counter-experiments, bootstrap analysis, and visualizations |

### Measured Execution Time

The complete experiment pipeline takes approximately **152 seconds** in the reference CPU environment.

| Item | Measurement |
|---|---:|
| Full pipeline execution time | ~152 seconds |
| Execution device | CPU |
| Experiment stages | M1, M2, M3 |

The measured runtime covers baseline evaluation, outlier injection, quantization experiments, error analysis, bootstrap analysis, and visualization generation.

> Actual runtime depends on CPU performance, memory availability, operating system, and system load. The reported value is a reference measurement, not a guaranteed execution time across different machines.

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

## Known Limitations

The following limitations should be considered when interpreting the experimental results.

1. **Limited model and dataset scope**

   The experiments use one fine-tuned BERT-Tiny checkpoint and the SST-2 sentiment classification dataset. The findings may not generalize directly to larger models, other architectures, or other datasets.

2. **Synthetic outlier injection**

   Outliers are introduced using controlled patterns such as `single`, `row_concentrated`, `spread_rows`, and `same_column`. These patterns help isolate numerical effects but may not represent every outlier distribution found in real-world neural network weights.

3. **Fake quantization**

   Quantized weights are reconstructed into FP32 before matrix multiplication. Therefore, the experiments evaluate numerical reconstruction errors rather than actual optimized INT8 inference performance.

   The reported CPU latency should not be interpreted as an INT8 inference speedup.

4. **CPU-only evaluation**

   Experiments are conducted on CPU. Performance measurements may differ on GPU or specialized hardware with optimized quantization kernels.

5. **Limited evaluation scope**

   Classification metrics and numerical reconstruction errors are evaluated on the selected model and validation dataset. Further experiments are needed to establish whether the observed numerical improvements consistently translate into better downstream performance.

6. **Runtime variability**

   Execution time depends on hardware and system load. The reported runtime is a reference measurement, not a guaranteed execution time across different machines.

## References

- [BERT-Tiny – Google](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2)
- [GLUE / SST-2 Dataset](https://huggingface.co/datasets/nyu-mll/glue)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [uv Documentation](https://docs.astral.sh/uv/)