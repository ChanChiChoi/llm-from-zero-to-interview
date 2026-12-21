#!/usr/bin/env python3
"""Hash a merged checkpoint and write its external deployment manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_FORMAT = "b25-checkpoint-artifact-v0.1"


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository.")
    return resolved


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative_path = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative_path).to_bytes(8, "big"))
        digest.update(relative_path)
        with file_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    artifact_dir = outside_repository(args.artifact_dir, "merged checkpoint")
    output = outside_repository(args.output, "checkpoint manifest")
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"Merged checkpoint directory does not exist: {artifact_dir}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {output}")
    manifest = {
        "format": MANIFEST_FORMAT,
        "candidate_id": args.candidate_id,
        "artifact_type": "merged_model",
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "artifact_sha256": tree_sha256(artifact_dir),
    }
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    print(json.dumps({"manifest": str(output), "manifest_sha256": hashlib.sha256(payload).hexdigest()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
