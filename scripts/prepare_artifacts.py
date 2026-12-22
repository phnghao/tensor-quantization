
import argparse
import hashlib
import json
import os
from pathlib import Path

import datasets
import huggingface_hub
import numpy as np
import torch
import transformers
from datasets import load_dataset
from rich.progress import track
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from a2q.config import ConfigLoader
from a2q.seeding import set_deterministic_env


def calculate_sha256(path: Path) -> str:
    """Calculate SHA-256 checksum of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_validation_jsonl(dataset, output_path: Path) -> None:
    """Save the fixed SST-2 validation split in original order."""
    rows = []

    for row in dataset:
        rows.append(
            {
                "idx": int(row["idx"]),
                "sentence": row["sentence"],
                "label": int(row["label"]),
            }
        )

    if len(rows) != 872:
        raise ValueError(
            f"Expected 872 samples, got {len(rows)}"
        )

    indices = [row["idx"] for row in rows]

    if indices != list(range(872)):
        raise ValueError(
            "SST-2 validation order is incorrect"
        )

    if any(row["label"] not in (0, 1) for row in rows):
        raise ValueError("Invalid SST-2 label")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"Saved validation dataset: {len(rows)} samples")


def tokenize_batch(batch, tokenizer, max_length):
    """Tokenize a batch of SST-2 sentences."""
    return tokenizer(
        batch["sentence"],
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )


def prepare_tokenized_dataset(
    dataset,
    tokenizer,
    max_length,
    keep_indices=False,
):
    """Tokenize data and return PyTorch-compatible columns."""
    remove_columns = ["sentence"]

    if not keep_indices:
        remove_columns.append("idx")

    tokenized = dataset.map(
        lambda batch: tokenize_batch(
            batch,
            tokenizer,
            max_length,
        ),
        batched=True,
        remove_columns=remove_columns,
        desc="Tokenizing SST-2",
    )

    tokenized = tokenized.rename_column(
        "label",
        "labels",
    )

    columns = [
        "input_ids",
        "attention_mask",
        "labels",
    ]

    if "token_type_ids" in tokenized.column_names:
        columns.append("token_type_ids")

    if keep_indices:
        columns.append("idx")

    tokenized.set_format(
        type="torch",
        columns=columns,
    )

    return tokenized


@torch.inference_mode()
def evaluate_model(model, data_loader):
    """Evaluate model on the fixed validation split."""
    model.eval()

    all_predictions = []
    all_labels = []
    all_logits = []

    total_loss = 0.0
    total_samples = 0

    for batch in track(data_loader, description="[cyan]Evaluating"):
        batch = {
            key: value
            for key, value in batch.items()
            if key != "idx"
        }

        outputs = model(**batch)

        labels = batch["labels"]
        predictions = outputs.logits.argmax(dim=-1)

        batch_size = labels.size(0)

        total_loss += outputs.loss.item() * batch_size
        total_samples += batch_size

        all_predictions.append(predictions.cpu())
        all_labels.append(labels.cpu())
        all_logits.append(outputs.logits.cpu())

    predictions = torch.cat(all_predictions)
    labels = torch.cat(all_labels)
    logits = torch.cat(all_logits)

    accuracy = (
        predictions == labels
    ).float().mean().item()

    true_positive = (
        (predictions == 1) & (labels == 1)
    ).sum().item()

    false_positive = (
        (predictions == 1) & (labels == 0)
    ).sum().item()

    false_negative = (
        (predictions == 0) & (labels == 1)
    ).sum().item()

    denominator = (
        2 * true_positive
        + false_positive
        + false_negative
    )

    f1 = (
        2 * true_positive / denominator
        if denominator > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "f1_positive": f1,
        "loss": total_loss / total_samples,
        "num_samples": total_samples,
        "logits": logits,
        "predictions": predictions,
    }


def write_readme(
    output_path: Path,
    config,
    metrics,
):
    """Document model and dataset provenance."""
    content = f"""# Data and Model Provenance

## Model

- Model ID: {config.artifacts.model_id}
- Revision: {config.artifacts.model_revision}
- Architecture: BERT-Tiny
- Task: SST-2 binary sequence classification
- Number of labels: 2
- License: Apache-2.0
- Source: https://huggingface.co/{config.artifacts.model_id}
- Fine-tuning source: SST-2 training split
- Fine-tuning epochs: {config.training.epochs}
- Learning rate: {config.training.learning_rate}
- Weight decay: {config.training.weight_decay}
- Seed: {config.settings.seed}

## Dataset

- Repository: {config.artifacts.dataset_id}
- Configuration: {config.artifacts.dataset_config}
- Revision: {config.artifacts.dataset_revision}
- Training split: {config.artifacts.train_split}
- Validation split: {config.artifacts.validation_split}
- Validation samples: 872
- Labels: 0 = Negative, 1 = Positive
- Dataset license metadata: other
- Licensing information:
  https://huggingface.co/datasets/nyu-mll/glue

## Validation Results

- Accuracy: {metrics["accuracy"]}
- Positive F1: {metrics["f1_positive"]}
- Loss: {metrics["loss"]}

## Environment

- Python: {__import__("platform").python_version()}
- PyTorch: {torch.__version__}
- Transformers: {transformers.__version__}
- Datasets: {datasets.__version__}

## Integrity

All frozen files are recorded with SHA-256
checksums in MANIFEST.json.
"""

    output_path.write_text(
        content,
        encoding="utf-8",
    )


def create_manifest(
    data_dir: Path,
    manifest_path: Path,
    config,
):
    """Create manifest with checksums of frozen artifacts."""
    files = {}

    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue

        if path == manifest_path:
            continue

        relative_path = path.relative_to(data_dir).as_posix()

        files[relative_path] = {
            "sha256": calculate_sha256(path),
            "size_bytes": path.stat().st_size,
        }

    manifest = {
        "model": {
            "model_id": config.artifacts.model_id,
            "revision": config.artifacts.model_revision,
        },
        "dataset": {
            "dataset_id": config.artifacts.dataset_id,
            "configuration": config.artifacts.dataset_config,
            "revision": config.artifacts.dataset_revision,
            "validation_samples": 872,
        },
        "environment": {
            "python": __import__("platform").python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
        "training": {
            "seed": config.settings.seed,
            "epochs": config.training.epochs,
            "learning_rate": config.training.learning_rate,
            "weight_decay": config.training.weight_decay,
            "batch_size": config.inference.batch_size,
            "max_length": config.inference.max_length,
        },
        "files": files,
    }

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Created manifest: {manifest_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config.yaml",
    )

    args = parser.parse_args()

    config = ConfigLoader(args.config).load()

    # Preparation requires Internet.
    # Remove offline flags that may have been set in the shell.
    for variable in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_DATASETS_OFFLINE",
    ):
        os.environ.pop(variable, None)

    set_deterministic_env(
        seed=config.settings.seed,
        num_threads=config.settings.cpu_threads,
        offline_mode=False,
    )

    device = torch.device("cpu")

    checkpoint_dir = config.paths.checkpoint_dir
    dataset_path = config.paths.dataset_path
    manifest_path = config.paths.manifest_path
    data_dir = manifest_path.parent

    if (checkpoint_dir / "model.safetensors").exists():
        raise FileExistsError(
            "A fine-tuned checkpoint already exists. "
            "Do not fine-tune it again."
        )

    print("Loading pretrained BERT-Tiny...")

    tokenizer = AutoTokenizer.from_pretrained(
        config.artifacts.model_id,
        revision=config.artifacts.model_revision,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        config.artifacts.model_id,
        revision=config.artifacts.model_revision,
        num_labels=2,
    )

    model.config.id2label = {
        0: "NEGATIVE",
        1: "POSITIVE",
    }

    model.config.label2id = {
        "NEGATIVE": 0,
        "POSITIVE": 1,
    }

    model.config.problem_type = "single_label_classification"

    print("Loading SST-2 dataset...")

    train_dataset = load_dataset(
        config.artifacts.dataset_id,
        config.artifacts.dataset_config,
        split=config.artifacts.train_split,
        revision=config.artifacts.dataset_revision,
    )

    validation_dataset = load_dataset(
        config.artifacts.dataset_id,
        config.artifacts.dataset_config,
        split=config.artifacts.validation_split,
        revision=config.artifacts.dataset_revision,
    )

    if len(validation_dataset) != 872:
        raise ValueError(
            f"Expected 872 validation samples, "
            f"got {len(validation_dataset)}"
        )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    save_validation_jsonl(
        validation_dataset,
        dataset_path,
    )

    max_length = config.inference.max_length
    batch_size = config.inference.batch_size

    train_encoded = prepare_tokenized_dataset(
        train_dataset,
        tokenizer,
        max_length,
    )

    validation_encoded = prepare_tokenized_dataset(
        validation_dataset,
        tokenizer,
        max_length,
    )

    generator = torch.Generator()
    generator.manual_seed(config.settings.seed)

    train_loader = DataLoader(
        train_encoded,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_encoded,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    epoch_losses = []

    print("Starting one-time fine-tuning...")

    for epoch in range(config.training.epochs):
        model.train()

        total_loss = 0.0
        total_samples = 0

        for batch in track( train_loader, description=f"[cyan]Epoch {epoch + 1}/{config.training.epochs}[/cyan]"):
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            outputs = model(**batch)

            loss = outputs.loss

            loss.backward()
            optimizer.step()

            current_batch_size = batch["labels"].size(0)

            total_loss += loss.item() * current_batch_size
            total_samples += current_batch_size

        epoch_loss = total_loss / total_samples
        epoch_losses.append(epoch_loss)

        print(
            f"Epoch {epoch + 1}/{config.training.epochs} "
            f"- Training loss: {epoch_loss:.6f}"
        )

    print("Evaluating fine-tuned model...")

    metrics = evaluate_model(
        model,
        validation_loader,
    )

    print("Validation accuracy:", metrics["accuracy"])
    print("Validation F1:", metrics["f1_positive"])
    print("Validation loss:", metrics["loss"])

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_pretrained(
        checkpoint_dir,
        safe_serialization=True,
    )

    tokenizer.save_pretrained(checkpoint_dir)

    training_metadata = {
        "training_seed": config.settings.seed,
        "epochs": config.training.epochs,
        "learning_rate": config.training.learning_rate,
        "weight_decay": config.training.weight_decay,
        "epoch_losses": epoch_losses,
        "validation_metrics": {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        },
    }

    metadata_path = checkpoint_dir / "training_metadata.json"

    metadata_path.write_text(
        json.dumps(
            training_metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    readme_path = data_dir / "README_data.md"

    readme_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_readme(
        readme_path,
        config,
        metrics,
    )

    create_manifest(
        data_dir,
        manifest_path,
        config,
    )

    print("Preparation completed successfully.")
    print("Checkpoint:", checkpoint_dir)
    print("Validation dataset:", dataset_path)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
