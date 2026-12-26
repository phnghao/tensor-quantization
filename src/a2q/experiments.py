"""Run the end-to-end A2Q quantization experiment pipeline."""

from __future__ import annotations

import json
import platform
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch import nn
from torch.utils.data import DataLoader

from a2q.benchmark import measure_serialized_size_bytes
from a2q.channel_errors import (
    compare_pt_pc_channel_errors,
    compute_single_layer_output_error,
    summarize_channel_errors,
)
from a2q.config import AppConfig, ConfigLoader
from a2q.counterexperiments import (
    same_column_axis_comparison,
    spread_row_sweep,
)
from a2q.data_io import (
    SST2TensorDataset,
    create_validation_dataloader,
    load_tokenized_dataset,
    load_tokenizer,
)
from a2q.error_analysis import (
    compute_tensor_error_metrics,
    decompose_clip_round_error,
)
from a2q.evaluate import (
    benchmark_inference,
    compute_classification_metrics,
    run_inference,
)
from a2q.fp16 import apply_fp16_weight_only
<<<<<<< HEAD
=======
from a2q.int8_pc import quantize_int8_per_channel
>>>>>>> develop
from a2q.model_io import (
    clone_model,
    get_linear_weight,
    load_model,
    set_linear_weight,
)
from a2q.outliers import OutlierPattern, inject_outliers
from a2q.plots import (
    plot_channel_mse,
    plot_same_column_axis_comparison,
    plot_spread_row_sweep,
)
from a2q.quant import quantize_int8_per_tensor
from a2q.results_io import write_json, write_table_csv
from a2q.seeding import set_deterministic_env
from a2q.tensor_stats import (
    collect_linear_weight_stats,
    save_tensor_stats,
)
from a2q.uncertainty import paired_bootstrap_ci

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _create_progress() -> Progress:
    """Create a standardized Rich progress bar for experiment loops."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )


def _check_artifacts(config: AppConfig) -> None:
    """Check that local model and validation data are prepared."""
    if not config.paths.checkpoint_dir.is_dir():
        raise FileNotFoundError(
            "Model checkpoint is missing. "
            "Run scripts/prepare_artifacts.py first."
        )

    if not config.paths.dataset_path.is_file():
        raise FileNotFoundError(
            "SST-2 validation data is missing. "
            "Run scripts/prepare_artifacts.py first."
        )


def _load_validation_data(
    config: AppConfig,
) -> tuple[SST2TensorDataset, DataLoader]:
    """Load the frozen validation dataset and create its DataLoader."""
    tokenizer = load_tokenizer(config.paths.checkpoint_dir)

    dataset = load_tokenized_dataset(
        jsonl_path=config.paths.dataset_path,
        tokenizer=tokenizer,
        max_length=config.inference.max_length,
        expected_samples=872,
    )

    dataloader = create_validation_dataloader(
        dataset,
        batch_size=config.inference.batch_size,
        seed=config.settings.seed,
    )

    return dataset, dataloader


def _resolve_linear_module(
    modules: dict[str, nn.Module],
    configured_name: str,
) -> tuple[str, nn.Linear]:
    """Resolve a configured weight name to its Linear module."""
    module_name = configured_name.removesuffix(".weight")

    candidate = modules.get(module_name)
    if isinstance(candidate, nn.Linear):
        return module_name, candidate

    matches = [
        (name, module)
        for name, module in modules.items()
        if name.endswith(f".{module_name}")
        and isinstance(module, nn.Linear)
    ]

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise KeyError(
            f"Cannot find Linear layer: {configured_name}"
        )

    raise KeyError(
        f"Ambiguous Linear layer: {configured_name}"
    )


def _load_target_layers(
    config: AppConfig,
) -> list[tuple[str, str, nn.Linear]]:
    """Load configured target Linear layers."""
    model = load_model(config.paths.checkpoint_dir)
    modules = dict(model.named_modules())

    targets: list[tuple[str, str, nn.Linear]] = []
    for configured_name in config.outliers.target_layers:
        module_name, module = _resolve_linear_module(
            modules,
            configured_name,
        )
        targets.append((configured_name, module_name, module))

    return targets


def _normalize_clip_percentile(raw_percentile: float) -> float:
    """Convert decimal percentile (e.g. 0.999) to (0, 100] scale (99.9) for quant.py."""
    value = float(raw_percentile)
    if 0.0 < value <= 1.0:
        return value * 100.0
    return value


<<<<<<< HEAD
=======
def _compute_outlier_aware_mse(
    reference: torch.Tensor,
    reconstructed: torch.Tensor,
    coordinates: list[tuple[int, int]],
) -> dict[str, float | int | None]:
    """Compute overall, outlier-excluded, affected-channel, and unaffected-channel MSE."""
    ref = reference.detach().to(torch.float64)
    rec = reconstructed.detach().to(torch.float64)
    sq_err = (ref - rec).square()

    # Mask excluding exactly the injected outlier entries
    non_outlier_mask = torch.ones_like(sq_err, dtype=torch.bool)
    affected_rows: set[int] = set()
    for r, c in coordinates:
        non_outlier_mask[r, c] = False
        affected_rows.add(int(r))

    all_rows_mask = torch.ones(ref.shape[0], dtype=torch.bool, device=ref.device)
    for r in affected_rows:
        all_rows_mask[r] = False

    mse_all = float(sq_err.mean().item())
    mse_excluding_outliers = (
        float(sq_err[non_outlier_mask].mean().item())
        if bool(non_outlier_mask.any())
        else None
    )

    affected_indices = sorted(affected_rows)
    mse_affected_channels = (
        float(sq_err[affected_indices, :].mean().item())
        if affected_indices
        else None
    )
    mse_unaffected_channels = (
        float(sq_err[all_rows_mask, :].mean().item())
        if bool(all_rows_mask.any())
        else None
    )

    return {
        "mse_all": mse_all,
        "mse_excluding_outliers": mse_excluding_outliers,
        "mse_affected_channels": mse_affected_channels,
        "mse_unaffected_channels": mse_unaffected_channels,
        "num_affected_channels": len(affected_indices),
        "num_unaffected_channels": int(all_rows_mask.sum().item()),
    }


>>>>>>> develop
# ---------------------------------------------------------------------------
# Clean-model baselines & stability
# ---------------------------------------------------------------------------


def run_tensor_statistics(config: AppConfig) -> None:
    """Collect statistics of the clean model's Linear weights."""
    print("\n=== Clean tensor statistics ===")

    model = load_model(config.paths.checkpoint_dir)
    rows = collect_linear_weight_stats(model)

    output_path = config.paths.results_dir / "tensor_stats_clean.csv"
    save_tensor_stats(rows, output_path)

    print("Number of Linear layers:", len(rows))
    print("Saved:", output_path)


def run_fp32_baseline(config: AppConfig) -> None:
    """Run and save the clean FP32 baseline."""
    print("\n=== FP32 baseline ===")

    model = load_model(config.paths.checkpoint_dir)
    dataset, dataloader = _load_validation_data(config)

    outputs, timing = benchmark_inference(
        model,
        dataloader,
        warmup_runs=config.evaluation.warmup_runs,
        benchmark_runs=config.evaluation.benchmark_runs,
    )

    metrics = compute_classification_metrics(
        outputs["logits"],
        outputs["labels"],
    )

    num_samples = len(dataset)

    metrics.update({
        "num_samples": num_samples,
        "warmup_runs": config.evaluation.warmup_runs,
        "benchmark_runs": config.evaluation.benchmark_runs,
        "inference_latency_mean_s": timing["mean_s"],
        "inference_latency_std_s": timing["std_s"],
        "inference_latency_median_s": timing["median_s"],
        "inference_latency_ms_per_sample": (
            timing["mean_s"] * 1000 / num_samples
        ),
    })

    results_dir = config.paths.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.save(outputs["logits"], results_dir / "fp32_logits.pt")
    torch.save(
        {
            "idx": outputs["idx"],
            "labels": outputs["labels"],
            "predictions": outputs["logits"].argmax(dim=1),
        },
        results_dir / "fp32_predictions.pt",
    )

    write_json(metrics, results_dir / "fp32_metrics.json")

    print("Validation samples:", num_samples)
    print("Accuracy:", metrics["accuracy"])
    print("Positive F1:", metrics["f1_positive"])
    print("Validation loss:", metrics["loss"])
    print("Mean inference time (s):", timing["mean_s"])


def run_fp32_stability(config: AppConfig) -> None:
    """Check that repeated FP32 inference produces identical results."""
    print("\n=== FP32 stability check ===")

    model = load_model(config.paths.checkpoint_dir)
    dataset, dataloader = _load_validation_data(config)

    outputs = [run_inference(model, dataloader) for _ in range(3)]
    reference = outputs[0]

    logits_identical = all(
        torch.equal(reference["logits"], item["logits"])
        for item in outputs[1:]
    )

    predictions = [item["logits"].argmax(dim=1) for item in outputs]
    predictions_identical = all(
        torch.equal(predictions[0], item)
        for item in predictions[1:]
    )

    indices_identical = all(
        torch.equal(reference["idx"], item["idx"])
        for item in outputs[1:]
    )

    max_abs_difference = max(
        (reference["logits"] - item["logits"]).abs().max().item()
        for item in outputs[1:]
    )

    result = {
        "num_runs": len(outputs),
        "num_samples": len(dataset),
        "logits_identical": logits_identical,
        "predictions_identical": predictions_identical,
        "indices_identical": indices_identical,
        "max_abs_logit_difference": max_abs_difference,
        "stable": (
            logits_identical
            and predictions_identical
            and indices_identical
        ),
    }

    write_json(result, config.paths.results_dir / "fp32_stability.json")

    print("Logits identical:", logits_identical)
    print("Predictions identical:", predictions_identical)
    print("Sample order identical:", indices_identical)
    print("Maximum absolute difference:", max_abs_difference)
    print("Stable:", result["stable"])

    if not result["stable"]:
        raise RuntimeError("FP32 stability check failed")


def run_fp16_experiment(config: AppConfig) -> None:
    """Run FP16 weight-only fake quantization and evaluate its errors."""
    print("\n=== FP16 weight-only experiment ===")

    results_dir = config.paths.results_dir
    fp32_logits_path = results_dir / "fp32_logits.pt"

    if not fp32_logits_path.is_file():
        raise FileNotFoundError(
            "FP32 baseline is missing. Run the full pipeline first."
        )

    clean_model = load_model(config.paths.checkpoint_dir)
    fp16_model, layer_stats, weight_stats = apply_fp16_weight_only(clean_model)
    dataset, dataloader = _load_validation_data(config)

    outputs, timing = benchmark_inference(
        fp16_model,
        dataloader,
        warmup_runs=config.evaluation.warmup_runs,
        benchmark_runs=config.evaluation.benchmark_runs,
    )

    metrics = compute_classification_metrics(
        outputs["logits"],
        outputs["labels"],
    )

    fp32_logits = torch.load(
        fp32_logits_path,
        map_location="cpu",
        weights_only=True,
    )
    fp16_logits = outputs["logits"]

    if fp32_logits.shape != fp16_logits.shape:
        raise ValueError("FP16 and FP32 logits have different shapes")

    expected_indices = torch.arange(len(dataset))
    if not torch.equal(outputs["idx"], expected_indices):
        raise ValueError("FP16 validation sample order is incorrect")

    logits_difference = fp16_logits - fp32_logits
    fp32_logit_norm = torch.linalg.vector_norm(
        fp32_logits.to(torch.float64)
    ).item()
    logit_error_norm = torch.linalg.vector_norm(
        logits_difference.to(torch.float64)
    ).item()

    fp32_predictions = fp32_logits.argmax(dim=1)
    fp16_predictions = fp16_logits.argmax(dim=1)

    metrics.update({
        "num_samples": len(dataset),
        "warmup_runs": config.evaluation.warmup_runs,
        "benchmark_runs": config.evaluation.benchmark_runs,
        "inference_latency_mean_s": timing["mean_s"],
        "inference_latency_std_s": timing["std_s"],
        "inference_latency_median_s": timing["median_s"],
        "logits_mse": F.mse_loss(fp16_logits, fp32_logits).item(),
        "logits_relative_l2_error": (
            logit_error_norm / fp32_logit_norm
            if fp32_logit_norm > 0
            else 0.0
        ),
        "prediction_flip_rate": (
            fp16_predictions != fp32_predictions
        ).float().mean().item(),
        "weight_quantization": weight_stats,
    })

    torch.save(fp16_logits, results_dir / "fp16_logits.pt")
    torch.save(
        {
            "idx": outputs["idx"],
            "labels": outputs["labels"],
            "predictions": fp16_predictions,
        },
        results_dir / "fp16_predictions.pt",
    )

    write_json(metrics, results_dir / "fp16_metrics.json")
    write_table_csv(layer_stats, results_dir / "fp16_weight_stats.csv")

    print("Accuracy:", metrics["accuracy"])
    print("Positive F1:", metrics["f1_positive"])
    print("Validation loss:", metrics["loss"])
    print("Logits MSE:", metrics["logits_mse"])
    print("Logits relative L2 error:", metrics["logits_relative_l2_error"])
    print("Prediction flip rate:", metrics["prediction_flip_rate"])
    print("Weight statistics:", weight_stats)
    print("Mean inference time (s):", timing["mean_s"])


# ---------------------------------------------------------------------------
<<<<<<< HEAD
# Outlier sensitivity & INT8 per-tensor quantization sweeps
=======
# Outlier sensitivity & INT8 PT / PT-clip / PC comparisons on shared tensors
>>>>>>> develop
# ---------------------------------------------------------------------------


def run_outlier_and_int8_pt_experiments(
    config: AppConfig,
<<<<<<< HEAD
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run outlier injection sweeps for INT8-PT and INT8-PT-clip."""
    print("\n=== Outlier sensitivity & INT8-PT / INT8-PT-clip ===")
=======
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run outlier injection sweeps comparing INT8-PT, INT8-PT-clip, and INT8-PC."""
    print("\n=== Outlier sensitivity & INT8-PT / INT8-PT-clip / INT8-PC ===")
>>>>>>> develop

    clean_model = load_model(config.paths.checkpoint_dir)
    clean_modules = dict(clean_model.named_modules())
    _, dataloader = _load_validation_data(config)

    clip_percentile = _normalize_clip_percentile(
        config.quantization.clip_percentile
    )
    resolved_layers = [
        (configured_name, _resolve_linear_module(clean_modules, configured_name)[0])
        for configured_name in config.outliers.target_layers
    ]
    patterns: list[OutlierPattern] = list(config.outliers.patterns)  # type: ignore[arg-type]
    kappas = [float(k) for k in config.outliers.kappa_values]
    num_outliers = int(config.outliers.num_outliers)

    rows: list[dict[str, Any]] = []
    injection_logs: list[dict[str, Any]] = []
<<<<<<< HEAD
=======
    pt_vs_pc_rows: list[dict[str, Any]] = []
>>>>>>> develop

    results_dir = config.paths.results_dir
    fp32_metrics_path = results_dir / "fp32_metrics.json"
    if fp32_metrics_path.is_file():
        fp32_m = json.loads(fp32_metrics_path.read_text(encoding="utf-8"))
        fp32_state = {
            name: get_linear_weight(mod)
            for name, mod in clean_model.named_modules()
            if isinstance(mod, nn.Linear)
        }
        fp32_storage = measure_serialized_size_bytes(fp32_state, {"method": "fp32"})
        rows.append({
            "thiet_lap": "clean",
            "phuong_phap": "fp32",
            "layer_name": "all",
            "pattern": "none",
            "kappa": 1.0,
            "mse": 0.0,
<<<<<<< HEAD
=======
            "mse_excluding_outliers": "",
            "mse_affected_channels": "",
            "mse_unaffected_channels": "",
>>>>>>> develop
            "accuracy": fp32_m["accuracy"],
            "max_ae": 0.0,
            "mae": 0.0,
            "relative_frobenius": 0.0,
            "step_size": "",
            "dead_zone_fraction": 0.0,
            "clip_mse": 0.0,
            "round_mse": 0.0,
            "thoi_gian_s": fp32_m["inference_latency_median_s"],
            "bo_nho_byte": fp32_storage.total_bytes,
        })

    fp16_metrics_path = results_dir / "fp16_metrics.json"
    if fp16_metrics_path.is_file():
        fp16_m = json.loads(fp16_metrics_path.read_text(encoding="utf-8"))
        fp16_state = {
            name: get_linear_weight(mod).to(torch.float16)
            for name, mod in clean_model.named_modules()
            if isinstance(mod, nn.Linear)
        }
        fp16_storage = measure_serialized_size_bytes(fp16_state, {"method": "fp16"})
        rows.append({
            "thiet_lap": "clean",
            "phuong_phap": "fp16",
            "layer_name": "all",
            "pattern": "none",
            "kappa": 1.0,
            "mse": "",
<<<<<<< HEAD
=======
            "mse_excluding_outliers": "",
            "mse_affected_channels": "",
            "mse_unaffected_channels": "",
>>>>>>> develop
            "accuracy": fp16_m["accuracy"],
            "max_ae": "",
            "mae": "",
            "relative_frobenius": "",
            "step_size": "",
            "dead_zone_fraction": "",
            "clip_mse": 0.0,
            "round_mse": "",
            "thoi_gian_s": fp16_m["inference_latency_median_s"],
            "bo_nho_byte": fp16_storage.total_bytes,
        })

    total_injections = len(resolved_layers) * len(patterns) * len(kappas)

    with _create_progress() as progress:
        task_id = progress.add_task("Outlier sweep", total=total_injections)

<<<<<<< HEAD
        # Sweep: target_layer × pattern × kappa × {int8_pt, int8_pt_clip}
=======
        # Sweep: target_layer × pattern × kappa × {int8_pt, int8_pt_clip, int8_pc}
>>>>>>> develop
        for configured_name, module_name in resolved_layers:
            short_layer = module_name.removeprefix("bert.encoder.")
            for pattern in patterns:
                for kappa in kappas:
                    progress.update(
                        task_id,
                        description=f"{short_layer} | {pattern} | k={kappa:g}",
                    )

                    contam_model, inj_log = inject_outliers(
                        clean_model,
                        layer_name=module_name,
                        pattern=pattern,
                        kappa=kappa,
                        seed=config.settings.seed,
                        num_outliers=num_outliers,
                    )
                    injection_logs.append(inj_log.to_dict())

                    target_module = dict(contam_model.named_modules())[module_name]
                    contam_w = get_linear_weight(target_module)

<<<<<<< HEAD
                    for method_name, pctl in (
                        ("int8_pt", None),
                        ("int8_pt_clip", clip_percentile),
                    ):
                        q_res = quantize_int8_per_tensor(
                            contam_w,
                            clip_percentile=pctl,
                        )
                        metrics = compute_tensor_error_metrics(
                            contam_w,
                            q_res.w_hat,
                            step_size=q_res.scale,
                        )
                        decomp = decompose_clip_round_error(
                            contam_w,
                            q_res.w_clipped,
                            q_res.w_hat,
=======
                    per_method: dict[str, dict[str, Any]] = {}

                    for method_name in ("int8_pt", "int8_pt_clip", "int8_pc"):
                        if method_name == "int8_pc":
                            pc_res = quantize_int8_per_channel(contam_w, dim=0)
                            w_hat = pc_res.w_hat
                            w_clipped = contam_w
                            q_int8 = pc_res.q_int8
                            meta = pc_res.to_metadata_dict()
                            step_size_for_metrics = float(pc_res.scales.mean().item())
                        else:
                            pctl = None if method_name == "int8_pt" else clip_percentile
                            q_res = quantize_int8_per_tensor(
                                contam_w,
                                clip_percentile=pctl,
                            )
                            w_hat = q_res.w_hat
                            w_clipped = q_res.w_clipped
                            q_int8 = q_res.q_int8
                            meta = q_res.to_metadata_dict()
                            step_size_for_metrics = q_res.scale

                        metrics = compute_tensor_error_metrics(
                            contam_w,
                            w_hat,
                            step_size=step_size_for_metrics,
                        )
                        decomp = decompose_clip_round_error(
                            contam_w,
                            w_clipped,
                            w_hat,
                        )
                        outlier_mse = _compute_outlier_aware_mse(
                            contam_w,
                            w_hat,
                            inj_log.coordinates,
>>>>>>> develop
                        )

                        eval_model = clone_model(contam_model)
                        set_linear_weight(
                            dict(eval_model.named_modules())[module_name],
<<<<<<< HEAD
                            q_res.w_hat,
=======
                            w_hat,
>>>>>>> develop
                        )

                        t0 = time.perf_counter()
                        outputs = run_inference(eval_model, dataloader)
                        elapsed_s = time.perf_counter() - t0

                        cls_metrics = compute_classification_metrics(
                            outputs["logits"],
                            outputs["labels"],
                        )
                        storage = measure_serialized_size_bytes(
<<<<<<< HEAD
                            {module_name: q_res.q_int8},
                            {module_name: q_res.to_metadata_dict()},
=======
                            {module_name: q_int8},
                            {module_name: meta},
>>>>>>> develop
                        )

                        rows.append({
                            "thiet_lap": f"{pattern}_k{int(kappa)}",
                            "phuong_phap": method_name,
                            "layer_name": configured_name,
                            "pattern": pattern,
                            "kappa": kappa,
                            "mse": metrics.mse,
<<<<<<< HEAD
=======
                            "mse_excluding_outliers": outlier_mse["mse_excluding_outliers"],
                            "mse_affected_channels": outlier_mse["mse_affected_channels"],
                            "mse_unaffected_channels": outlier_mse["mse_unaffected_channels"],
>>>>>>> develop
                            "accuracy": cls_metrics["accuracy"],
                            "max_ae": metrics.max_ae,
                            "mae": metrics.mae,
                            "relative_frobenius": metrics.relative_frobenius,
                            "step_size": metrics.step_size,
                            "dead_zone_fraction": metrics.dead_zone_fraction,
                            "clip_mse": decomp.clip_mse,
                            "round_mse": decomp.round_mse,
                            "thoi_gian_s": elapsed_s,
                            "bo_nho_byte": storage.total_bytes,
                        })

<<<<<<< HEAD
                    progress.advance(task_id)

    print(
        f"Completed INT8-PT sweep: {len(rows)} rows, "
        f"{len(injection_logs)} injections."
    )
    return rows, injection_logs
=======
                        per_method[method_name] = {
                            **outlier_mse,
                            "accuracy": cls_metrics["accuracy"],
                        }

                    pt_info = per_method["int8_pt"]
                    pc_info = per_method["int8_pc"]
                    pt_unaff = pt_info["mse_unaffected_channels"]
                    pc_unaff = pc_info["mse_unaffected_channels"]

                    pt_vs_pc_rows.append({
                        "layer_name": configured_name,
                        "module_name": module_name,
                        "pattern": pattern,
                        "kappa": kappa,
                        "seed": config.settings.seed,
                        "num_outliers": len(inj_log.coordinates),
                        "num_affected_channels": pt_info["num_affected_channels"],
                        "num_unaffected_channels": pt_info["num_unaffected_channels"],
                        "mse_pt_all": pt_info["mse_all"],
                        "mse_pc_all": pc_info["mse_all"],
                        "mse_pt_no_outlier": pt_info["mse_excluding_outliers"],
                        "mse_pc_no_outlier": pc_info["mse_excluding_outliers"],
                        "mse_pt_affected_ch": pt_info["mse_affected_channels"],
                        "mse_pc_affected_ch": pc_info["mse_affected_channels"],
                        "mse_pt_unaffected_ch": pt_unaff,
                        "mse_pc_unaffected_ch": pc_unaff,
                        "mse_ratio_unaffected_pt_over_pc": (
                            pt_unaff / pc_unaff
                            if pt_unaff is not None and pc_unaff not in (None, 0.0)
                            else None
                        ),
                        "accuracy_pt": pt_info["accuracy"],
                        "accuracy_pc": pc_info["accuracy"],
                    })

                    progress.advance(task_id)

    print(
        f"Completed outlier sweep: {len(rows)} rows, "
        f"{len(injection_logs)} injections, "
        f"{len(pt_vs_pc_rows)} PT-vs-PC pairs."
    )
    return rows, injection_logs, pt_vs_pc_rows
>>>>>>> develop


# ---------------------------------------------------------------------------
# Per-channel quantization, error analysis, counter-experiments & plots
# ---------------------------------------------------------------------------


def run_int8_pc_experiment(
    config: AppConfig,
) -> dict[str, list[dict[str, object]]]:
<<<<<<< HEAD
    """Run INT8-PT versus INT8-PC weight quantization comparisons."""
    print("\n=== INT8-PC experiment ===")
=======
    """Run INT8-PT versus INT8-PC weight quantization comparisons on clean weights."""
    print("\n=== INT8-PC experiment (clean weights) ===")
>>>>>>> develop

    targets = _load_target_layers(config)
    channel_results: dict[str, list[dict[str, object]]] = {}

    for configured_name, _module_name, module in targets:
        weight = module.weight.detach().cpu().clone()
        rows = compare_pt_pc_channel_errors(weight)
        channel_results[configured_name] = rows
        print("Analyzed:", configured_name)

    return channel_results


def run_channel_error_analysis(
    config: AppConfig,
    channel_results: dict[str, list[dict[str, object]]],
) -> None:
    """Analyze weight and isolated layer output errors."""
    print("\n=== Channel error analysis ===")

    tables_dir = config.paths.results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    detail_rows = []
    output_rows = []

    model = load_model(config.paths.checkpoint_dir)
    modules = dict(model.named_modules())

    resolved_targets = [
        (configured_name, *_resolve_linear_module(modules, configured_name))
        for configured_name in config.outliers.target_layers
    ]

    _, validation_loader = _load_validation_data(config)

    try:
        first_batch = next(iter(validation_loader))
    except StopIteration as exc:
        raise RuntimeError("Validation DataLoader is empty.") from exc

    model_inputs = {
        key: value
        for key, value in first_batch.items()
        if key in {"input_ids", "attention_mask", "token_type_ids"}
    }

    captured_inputs: dict[str, torch.Tensor] = {}
    hooks = []

    for configured_name, _module_name, module in resolved_targets:
        def capture_input(
            _module: nn.Module,
            args: tuple[Any, ...],
            key: str = configured_name,
        ) -> None:
            captured_inputs[key] = args[0].detach().cpu().clone()

        hooks.append(module.register_forward_pre_hook(capture_input))

    try:
        model.eval()
        with torch.inference_mode():
            model(**model_inputs)
    finally:
        for hook in hooks:
            hook.remove()

    for configured_name, module_name, module in resolved_targets:
        rows = channel_results[configured_name]
        summary = summarize_channel_errors(rows)

        summary_rows.append({
            "layer_name": configured_name,
            "module_name": module_name,
            **summary,
        })

        detail_rows.extend(
            {
                "layer_name": configured_name,
                "module_name": module_name,
                **row,
            }
            for row in rows
        )

        weight = module.weight.detach().cpu().clone()
        bias = (
            module.bias.detach().cpu().clone()
            if module.bias is not None
            else None
        )
        activation = captured_inputs[configured_name]

        for method in ("pt", "pc"):
            error = compute_single_layer_output_error(
                activation,
                weight,
                bias=bias,
                method=method,
            )
            output_rows.append({
                "layer_name": configured_name,
                "module_name": module_name,
                "method": method,
                **error,
            })

    write_table_csv(summary_rows, tables_dir / "channel_error_summary.csv")
    write_table_csv(detail_rows, tables_dir / "channel_error_detail.csv")
    write_table_csv(output_rows, tables_dir / "single_layer_output_error.csv")
    print("Saved channel error analysis:", tables_dir)


def run_counterexperiments(
    config: AppConfig,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Run CX2 spread-row and CX3 same-column experiments."""
    print("\n=== Counter-experiments ===")

    targets = _load_target_layers(config)
    cx2_rows: list[dict[str, object]] = []
    cx3_rows: list[dict[str, object]] = []
    total_steps = len(targets) * len(config.outliers.kappa_values)

    with _create_progress() as progress:
        task_id = progress.add_task("Counter-experiments", total=total_steps)

        for configured_name, module_name, module in targets:
            short_layer = module_name.removeprefix("bert.encoder.")
            weight = module.weight.detach().cpu().clone()

            valid_counts = [
                int(count)
                for count in config.outliers.spread_row_counts
                if 0 < int(count) <= weight.shape[0]
            ]
            if not valid_counts:
                raise ValueError(
                    f"No valid spread_row_counts for {configured_name}"
                )

            for kappa_value in config.outliers.kappa_values:
                kappa = float(kappa_value)
                progress.update(
                    task_id,
                    description=f"CX2/CX3 | {short_layer} | k={kappa:g}",
                )

                sweep = spread_row_sweep(
                    weight,
                    spread_row_counts=valid_counts,
                    kappa=kappa,
                    seed=config.settings.seed,
                )
                cx2_rows.extend(
                    {
                        "layer_name": configured_name,
                        "module_name": module_name,
                        **row,
                    }
                    for row in sweep
                )

                cx3 = same_column_axis_comparison(
                    weight,
                    num_outliers=min(
                        int(config.outliers.num_outliers),
                        int(weight.shape[0]),
                    ),
                    kappa=kappa,
                    seed=config.settings.seed,
                )
                cx3_rows.append({
                    "layer_name": configured_name,
                    "module_name": module_name,
                    **cx3,
                })

                progress.advance(task_id)

    tables_dir = config.paths.results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_table_csv(cx2_rows, tables_dir / "cx2_spread_rows.csv")
    write_table_csv(cx3_rows, tables_dir / "cx3_same_column.csv")
    print("Saved counter-experiments:", tables_dir)

    return cx2_rows, cx3_rows


def run_uncertainty_analysis(
    config: AppConfig,
    channel_results: dict[str, list[dict[str, object]]],
) -> list[dict[str, object]]:
    """Calculate paired Bootstrap confidence intervals."""
    print("\n=== Bootstrap uncertainty analysis ===")

    bootstrap_rows: list[dict[str, object]] = []

    with _create_progress() as progress:
        task_id = progress.add_task(
            "Bootstrap CI",
            total=len(channel_results),
        )

        for configured_name, rows in channel_results.items():
            short_layer = configured_name.removeprefix("bert.encoder.")
            progress.update(
                task_id,
                description=f"Bootstrap | {short_layer}",
            )
            ci = paired_bootstrap_ci(
                [float(row["mse_pt"]) for row in rows],
                [float(row["mse_pc"]) for row in rows],
                samples=config.evaluation.bootstrap_samples,
                confidence_level=config.evaluation.confidence_level,
                seed=config.settings.seed,
            )
            bootstrap_rows.append({
                "layer_name": configured_name,
                **ci,
            })
            progress.advance(task_id)

    tables_dir = config.paths.results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_table_csv(bootstrap_rows, tables_dir / "bootstrap_pc_vs_pt.csv")
    print("Saved Bootstrap results:", tables_dir)

    return bootstrap_rows


def run_quantization_plots(
    config: AppConfig,
    channel_results: dict[str, list[dict[str, object]]],
    cx2_rows: list[dict[str, object]],
    cx3_rows: list[dict[str, object]],
) -> None:
    """Generate plots for quantization and counter-experiment results."""
    print("\n=== Quantization plots ===")

    figures_dir = config.paths.results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    targets = _load_target_layers(config)
    total_steps = len(targets) * (1 + len(config.outliers.kappa_values))

    with _create_progress() as progress:
        task_id = progress.add_task("Generating plots", total=total_steps)

        for configured_name, module_name, _module in targets:
            safe_name = module_name.replace(".", "_")
            short_layer = module_name.removeprefix("bert.encoder.")

            progress.update(
                task_id,
                description=f"Plot channel MSE | {short_layer}",
            )
            plot_channel_mse(
                channel_results[configured_name],
                figures_dir / f"channel_mse_{safe_name}.png",
            )
            progress.advance(task_id)

            for kappa_value in config.outliers.kappa_values:
                kappa = float(kappa_value)
                progress.update(
                    task_id,
                    description=f"Plot CX2/CX3 | {short_layer} | k={kappa:g}",
                )

                matching_cx2 = [
                    row
                    for row in cx2_rows
                    if row["layer_name"] == configured_name
                    and float(row["kappa"]) == kappa
                ]
                matching_cx3 = [
                    row
                    for row in cx3_rows
                    if row["layer_name"] == configured_name
                    and float(row["kappa"]) == kappa
                ]

                if matching_cx2:
                    plot_spread_row_sweep(
                        matching_cx2,
                        figures_dir / f"cx2_{safe_name}_k{kappa:g}.png",
                    )
                if matching_cx3:
                    plot_same_column_axis_comparison(
                        matching_cx3[0],
                        figures_dir / f"cx3_{safe_name}_k{kappa:g}.png",
                    )

                progress.advance(task_id)

    print("Saved plots:", figures_dir)


# ---------------------------------------------------------------------------
# Full end-to-end entry point
# ---------------------------------------------------------------------------


def run_all(config_path: str | Path = "config.yaml") -> None:
    """Execute the full experiment pipeline using frozen local artifacts."""
    cfg_path = Path(config_path)
    config = ConfigLoader(str(cfg_path)).load()

    set_deterministic_env(
        seed=config.settings.seed,
        num_threads=config.settings.cpu_threads,
        offline_mode=config.settings.offline_mode,
    )

    _check_artifacts(config)
    results_dir = config.paths.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_path, results_dir / "config_used.yaml")

    start_all = time.perf_counter()

    # Clean-model baselines & stability
    run_tensor_statistics(config)
    run_fp32_baseline(config)
    run_fp32_stability(config)
    run_fp16_experiment(config)

<<<<<<< HEAD
    # Outlier injection & INT8 per-tensor sweeps
    summary_rows, injection_logs = run_outlier_and_int8_pt_experiments(config)

    # Per-channel quantization, error analysis, counter-experiments & plots
=======
    # Outlier injection & INT8-PT / INT8-PT-clip / INT8-PC sweeps
    summary_rows, injection_logs, pt_vs_pc_rows = (
        run_outlier_and_int8_pt_experiments(config)
    )

    # Clean-weight per-channel analysis, counter-experiments & plots
>>>>>>> develop
    channel_results = run_int8_pc_experiment(config)
    run_channel_error_analysis(config, channel_results)
    cx2_rows, cx3_rows = run_counterexperiments(config)
    run_uncertainty_analysis(config, channel_results)
    run_quantization_plots(config, channel_results, cx2_rows, cx3_rows)

    # Export unified summary artifacts
<<<<<<< HEAD
    write_table_csv(summary_rows, results_dir / "ket_qua.csv")
=======
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_table_csv(summary_rows, results_dir / "ket_qua.csv")
    write_table_csv(pt_vs_pc_rows, tables_dir / "pt_vs_pc_on_outliers.csv")
>>>>>>> develop
    write_json(injection_logs, results_dir / "injection_log.json")

    total_runtime_s = time.perf_counter() - start_all
    run_meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config_path": str(cfg_path),
        "seed": config.settings.seed,
        "offline_mode": config.settings.offline_mode,
        "total_rows": len(summary_rows),
        "total_injections": len(injection_logs),
<<<<<<< HEAD
=======
        "total_pt_vs_pc_pairs": len(pt_vs_pc_rows),
>>>>>>> develop
        "total_runtime_s": round(total_runtime_s, 3),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    write_json(run_meta, results_dir / "run_meta.json")

    print(
        f"\nAll experiments completed in {total_runtime_s:.2f}s "
        f"-> {results_dir / 'ket_qua.csv'}"
    )
