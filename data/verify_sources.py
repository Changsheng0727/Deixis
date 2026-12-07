from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

from .downloader import list_gcs_objects, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("sources.yaml"))
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    api = HfApi()
    failed = False
    for source in manifest["sources"]:
        if source.get("status") == "MISSING":
            print(f"MISSING {source['name']}: {'; '.join(source['tried'])}")
            continue
        if "gcs" in source:
            names = list_gcs_objects(source["gcs"])
            matches = len(names) > 0
            print(f"{'OK' if matches else 'MISMATCH'} {source['name']} {source['gcs']['bucket']} objects={len(names)}")
            failed = failed or not matches
            continue
        info = api.dataset_info(source["repo_id"], revision=source["revision"])
        matches = info.sha == source["revision"]
        print(f"{'OK' if matches else 'MISMATCH'} {source['name']} {source['repo_id']} {info.sha}")
        failed = failed or not matches
        for label, repo_key, revision_key in (
            ("supplemental", "repo_id", "revision"),
            ("image_repo", "image_repo_id", "image_revision"),
        ):
            details = source.get(label) if label == "supplemental" else source
            repo_id = details.get(repo_key) if details else None
            revision = details.get(revision_key) if details else None
            if not repo_id:
                continue
            extra = api.dataset_info(repo_id, revision=revision)
            extra_matches = extra.sha == revision
            print(f"{'OK' if extra_matches else 'MISMATCH'} {source['name']}:{label} {repo_id} {extra.sha}")
            failed = failed or not extra_matches
    for benchmark in manifest.get("benchmarks", []):
        info = api.dataset_info(benchmark["repo_id"], revision=benchmark["revision"])
        matches = info.sha == benchmark["revision"]
        print(f"{'OK' if matches else 'MISMATCH'} benchmark:{benchmark['name']} {benchmark['repo_id']} {info.sha}")
        failed = failed or not matches
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
