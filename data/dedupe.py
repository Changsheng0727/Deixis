from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


class BKTree:
    def __init__(self) -> None:
        self.root: tuple[int, dict[int, Any]] | None = None

    def add(self, value: int) -> None:
        if self.root is None:
            self.root = (value, {})
            return
        node = self.root
        while True:
            distance = hamming(value, node[0])
            if distance == 0:
                return
            child = node[1].get(distance)
            if child is None:
                node[1][distance] = (value, {})
                return
            node = child

    def search(self, value: int, threshold: int) -> list[int]:
        found: list[int] = []

        def visit(node: tuple[int, dict[int, Any]]) -> None:
            distance = hamming(value, node[0])
            if distance <= threshold:
                found.append(node[0])
            lower = distance - threshold
            upper = distance + threshold
            for edge, child in node[1].items():
                if lower <= edge <= upper:
                    visit(child)

        if self.root:
            visit(self.root)
        return found


class Deduplicator:
    def __init__(self, threshold: int = 4) -> None:
        self.threshold = threshold
        self.tree = BKTree()
        self.owners: dict[int, list[tuple[str, str]]] = defaultdict(list)
        self.stats: dict[str, Counter[str]] = defaultdict(Counter)

    def keep(self, item: dict[str, Any]) -> bool:
        source = item["source"]
        self.stats[source]["input"] += 1
        if not item.get("_phash"):
            self.stats[source]["unhashed"] += 1
            return False
        value = int(item["_phash"], 16)
        identity = item.get("image_sha") or item["image_ref"]
        matches = self.tree.search(value, self.threshold)
        if any(owner_source != source for match in matches for owner_source, _ in self.owners[match]):
            self.stats[source]["dropped"] += 1
            return False
        same_image = False
        for match in matches:
            for owner_source, owner_image in self.owners[match]:
                if owner_source != source:
                    continue
                if owner_image == identity:
                    same_image = True
                else:
                    # near-duplicate of a different image from the same source
                    self.stats[source]["dropped"] += 1
                    return False
        if not same_image:
            self.tree.add(value)
            self.owners[value].append((source, identity))
            self.stats[source]["unique_images"] += 1
        self.stats[source]["kept"] += 1
        return True


def deduplicate(
    records: Iterable[dict[str, Any]], threshold: int = 4
) -> tuple[Iterator[dict[str, Any]], dict[str, dict[str, int]]]:
    deduper = Deduplicator(threshold)

    def generate() -> Iterator[dict[str, Any]]:
        for item in records:
            if deduper.keep(item):
                yield item

    return generate(), deduper.stats  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=int, default=4)
    args = parser.parse_args()
    records = (json.loads(line) for line in args.input.open() if line.strip())
    kept, stats = deduplicate(records, args.threshold)
    with args.output.open("w") as handle:
        for item in kept:
            handle.write(json.dumps(item) + "\n")
    print(json.dumps({key: dict(value) for key, value in stats.items()}, indent=2))


if __name__ == "__main__":
    main()

