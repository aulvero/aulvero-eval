#!/usr/bin/env python
"""Collect lm-evaluation-harness results under a directory into one Markdown table.

    python aulvero_eval/summarize.py results/kestrel-250m-instruct
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Preferred metric per task (first one found is reported).
METRICS = ["acc_norm,none", "acc,none", "exact_match,flexible-extract", "exact_match,strict-match",
           "prompt_level_strict_acc,none", "inst_level_strict_acc,none", "prompt_level_loose_acc,none"]


def collect(root: Path) -> dict[str, dict[str, tuple[str, float]]]:
    table: dict[str, dict[str, tuple[str, float]]] = {}
    for path in sorted(root.glob("*/**/results_*.json")):
        suite = path.relative_to(root).parts[0]
        results = json.loads(path.read_text()).get("results", {})
        for task, metrics in results.items():
            for name in METRICS:
                if name in metrics and isinstance(metrics[name], (int, float)):
                    table.setdefault(suite, {})[task] = (name.split(",")[0], float(metrics[name]))
                    if task == "ifeval" and name.startswith("prompt_level_strict"):
                        continue
                    break
            if task == "ifeval":
                for extra in ("prompt_level_strict_acc,none", "inst_level_strict_acc,none"):
                    if extra in metrics:
                        table.setdefault(suite, {})[f"ifeval/{extra.split(',')[0]}"] = (
                            extra.split(",")[0], float(metrics[extra]))
    return table


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    table = collect(root)
    if not table:
        print(f"No results under {root}")
        return
    print(f"# Evaluation summary: {root.name}\n")
    for suite, tasks in table.items():
        print(f"\n## {suite}\n\n| Task | Metric | Score |\n|---|---|---:|")
        for task, (metric, value) in sorted(tasks.items()):
            print(f"| {task} | {metric} | {100 * value:.1f} |")


if __name__ == "__main__":
    main()
