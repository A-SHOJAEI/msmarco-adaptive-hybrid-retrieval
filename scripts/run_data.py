#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msmarco_adaptive_hybrid_retrieval.config import load_config, save_run_config
from msmarco_adaptive_hybrid_retrieval.data.pipeline import prepare_data_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/prepare MS MARCO data.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    config = load_config(args.config)
    save_run_config(config, Path(config["paths"]["artifacts_root"]) / "resolved_config.json")
    manifest = prepare_data_pipeline(config)
    logging.getLogger(__name__).info("Data prepared with manifest keys: %s", sorted(manifest.keys()))


if __name__ == "__main__":
    main()
