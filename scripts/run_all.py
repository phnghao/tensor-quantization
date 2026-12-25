"""CLI entry point to run the full A2Q quantization experiment pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from a2q.experiments import run_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end A2Q quantization experiment pipeline offline on CPU."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to the YAML configuration file (default: config.yaml).",
    )
    args = parser.parse_args()
    run_all(config_path=args.config)


if __name__ == "__main__":
    main()
