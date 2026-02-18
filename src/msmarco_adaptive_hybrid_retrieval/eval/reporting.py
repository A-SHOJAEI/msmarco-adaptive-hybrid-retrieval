from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict


def render_report(results: Dict) -> str:
    lines = []
    lines.append("# Query-Adaptive Hybrid Retrieval Report")
    lines.append("")
    lines.append(f"Generated at (UTC): {datetime.now(timezone.utc).isoformat()}")
    lines.append("")
    lines.append("## Run Metadata")
    lines.append("")
    lines.append(f"- Run name: `{results.get('run_name', 'unknown')}`")
    lines.append(f"- Seed: `{results.get('seed', 'unknown')}`")
    lines.append(f"- Deterministic mode: `{results.get('deterministic', 'unknown')}`")
    lines.append(f"- Config: `{results.get('config_path', 'unknown')}`")
    lines.append("")
    lines.append("## Systems")
    lines.append("")

    for system_name, payload in results["systems"].items():
        metrics = payload["metrics"]
        lines.append(f"### {system_name}")
        lines.append("")
        lines.append(f"- Description: {payload['description']}")
        lines.append(f"- MRR@10: {metrics['MRR@10']:.6f}")
        lines.append(f"- Recall@100: {metrics['Recall@100']:.6f}")
        lines.append(f"- Recall@1000: {metrics['Recall@1000']:.6f}")
        lines.append(f"- nDCG@10: {metrics['nDCG@10']:.6f}")
        lines.append(f"- P95 latency (ms/query): {metrics['P95_latency_ms']:.3f}")
        lines.append(f"- Index size (bytes): {metrics['index_size_bytes']}")

        significance = payload.get("paired_bootstrap_vs_baseline")
        if significance is not None:
            lines.append(
                "- Paired bootstrap vs baseline "
                f"(n={significance['n_resamples']}): "
                f"mean diff={significance['mean_diff']:.6f}, "
                f"95% CI=[{significance['ci95_low']:.6f}, {significance['ci95_high']:.6f}], "
                f"p={significance['p_value_two_sided']:.6f}"
            )
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- Baseline is BM25-only first-stage retrieval.")
    lines.append("- Main system uses learned query-adaptive alpha(q) to fuse BM25 and dense scores.")
    lines.append("- Ablations include: no online hard-negative mining, fixed alpha=0.5 fusion, and dense-only retrieval.")
    lines.append("- Significance uses paired bootstrap on per-query MRR@10 against baseline.")
    return "\n".join(lines) + "\n"
