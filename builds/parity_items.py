"""Pick the parity item ids from a subset file and cut the bf16 reference rows.

The Colab parity jobs answer `count` ScreenSpot-Pro items taken with an even
stride over the sorted subset ids. The same ids select the reference rows from
a full bf16 predictions JSONL (runs/full/out.jsonl) for builds/parity.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def select_ids(subset_path: Path, count: int) -> list[str]:
    """Return `count` ids with an even stride over the sorted subset ids."""
    payload = json.loads(Path(subset_path).read_text(encoding="utf-8"))
    ids = payload["ids"] if isinstance(payload, dict) else payload
    ids = sorted(str(value) for value in ids)
    if len(ids) < count:
        raise ValueError(f"{subset_path}: {len(ids)} ids, fewer than {count}")
    step = len(ids) // count
    return ids[::step][:count]


def reference_rows(full_jsonl: Path, ids: list[str]) -> list[dict[str, Any]]:
    """Return the rows of `full_jsonl` named by `ids`, in the ids' order."""
    rows: dict[str, dict[str, Any]] = {}
    with Path(full_jsonl).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    missing = [item_id for item_id in ids if item_id not in rows]
    if missing:
        raise ValueError(f"{full_jsonl}: missing ids such as {missing[0]}")
    return [rows[item_id] for item_id in ids]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subset", type=Path)
    parser.add_argument("full_jsonl", type=Path, nargs="?")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ids = select_ids(args.subset, args.count)
    if args.full_jsonl is None:
        print(json.dumps(ids, indent=2))
        return
    rows = reference_rows(args.full_jsonl, ids)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if args.out is None:
        print(text, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
