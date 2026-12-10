"""Recompute exact, near-miss and refusal metrics from an existing predictions JSONL."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval_screenspot_pro import (
    load_existing_results,
    metrics_log_fields,
    near_miss_metrics,
    pass1_point_of,
    refusal_metrics,
    vote_metrics,
)


def rescore(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return the final-point metrics, refusal metrics, then pass-1 or vote metrics."""
    metrics: dict[str, Any] = {
        "near_miss": near_miss_metrics(records),
        "refusal": refusal_metrics(records),
    }
    if any("correct_pass1" in record for record in records):
        metrics["near_miss_pass1"] = near_miss_metrics(
            records, "correct_pass1", point_of=pass1_point_of
        )
    if any("correct_greedy" in record for record in records):
        metrics["vote"] = vote_metrics(records)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "jsonl", type=Path, help="predictions JSONL written by eval_screenspot_pro.py"
    )
    args = parser.parse_args(argv)
    records = load_existing_results(args.jsonl, repair=False)
    if not records:
        raise SystemExit(f"No records found in {args.jsonl}.")

    metrics = rescore(records)
    near_miss = metrics["near_miss"]
    log_fields = metrics_log_fields(
        near_miss,
        metrics.get("near_miss_pass1"),
        metrics.get("vote"),
        metrics["refusal"],
    )
    print(
        f"SCREENSPOT_PRO accuracy={near_miss['accuracy_percent']:.1f}% "
        f"items={near_miss['item_count']} {log_fields}"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
