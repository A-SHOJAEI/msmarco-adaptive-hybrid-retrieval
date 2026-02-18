#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msmarco_adaptive_hybrid_retrieval.config import load_config, save_run_config
from msmarco_adaptive_hybrid_retrieval.training.pipeline import train_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dense retriever and fusion gate.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    config = load_config(args.config)
    save_run_config(config, Path(config["paths"]["artifacts_root"]) / "resolved_config.json")
    summary = train_pipeline(config)
    logging.getLogger(__name__).info("Training complete for variants: %s", list(summary["variants"].keys()))


if __name__ == "__main__":
    main()
