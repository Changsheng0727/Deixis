"""Summarize a parity matrix: hits and point distance per variant vs one reference.

Each --variant label=path JSONL is compared with the reference JSONL using
builds/parity.py, and the per-variant results land in one summary JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from parity import compare_files, load_records


def parse_variant_flags(pairs: list[str]) -> dict[str, Path]:
    variants: dict[str, Path] = {}
    for pair in pairs:
        label, sep, path = pair.partition("=")
        if not sep or not label or not path:
            raise ValueError(f"--variant expects label=path, got {pair!r}")
        if label in variants:
            raise ValueError(f"Duplicate variant label: {label}")
        variants[label] = Path(path)
    return variants


def summarize(reference_path: Path, variants: dict[str, Path]) -> dict[str, Any]:
    reference = load_records(reference_path)
    return {
        "reference": {
            "path": str(reference_path),
            "item_count": len(reference),
            "hits": sum(int(record["correct"]) for record in reference.values()),
        },
        "variants": {
            label: compare_files(reference_path, path)
            for label, path in variants.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Predictions JSONL for one matrix variant. Repeatable.",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        variants = parse_variant_flags(args.variant)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not variants:
        raise SystemExit("At least one --variant LABEL=PATH is required.")
    summary = summarize(args.reference, variants)
    text = json.dumps(summary, indent=2, sort_keys=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
