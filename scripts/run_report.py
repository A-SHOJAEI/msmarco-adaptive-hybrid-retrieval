#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from msmarco_adaptive_hybrid_retrieval.config import load_config
from msmarco_adaptive_hybrid_retrieval.eval.reporting import render_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Render markdown report from artifacts/results.json.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    config = load_config(args.config)
    artifacts_root = Path(config["paths"]["artifacts_root"])

    results_path = artifacts_root / "results.json"
    report_path = artifacts_root / "report.md"

    if not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}. Run eval first.")

    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)

    report_path.write_text(render_report(results), encoding="utf-8")
    logging.getLogger(__name__).info("Wrote report to %s", report_path)


if __name__ == "__main__":
    main()
