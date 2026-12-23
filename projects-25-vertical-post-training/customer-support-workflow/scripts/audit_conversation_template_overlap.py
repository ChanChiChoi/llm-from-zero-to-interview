#!/usr/bin/env python3
"""Screen train/dev dialogue prefixes for exact and lexical near-duplicates.

Only aggregate similarity results and stable sample IDs are written. Dialogue
text stays in the local input files and is never copied to an output artifact.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


THRESHOLDS = (0.70, 0.80, 0.90)
SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_exact(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def load_longest_prefixes(
    path: Path, expected_split: str
) -> tuple[list[dict[str, Any]], int]:
    representatives: dict[str, dict[str, Any]] = {}
    sample_count = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            sample_count += 1
            row = json.loads(line)
            if row.get("split") != expected_split:
                raise ValueError(f"{path}:{line_number}: unexpected split")
            if row.get("sample_id") is None or row.get("convo_id") is None:
                raise ValueError(f"{path}:{line_number}: missing stable identifiers")
            text = row.get("role_tagged")
            if not isinstance(text, str):
                raise ValueError(f"{path}:{line_number}: role_tagged must be text")
            key = str(row["convo_id"])
            rank = (int(row["context_turn_count"]), int(row["source_turn_index"]))
            previous = representatives.get(key)
            if previous is None or rank > previous["rank"]:
                representatives[key] = {
                    "sample_id": str(row["sample_id"]),
                    "text": text,
                    "rank": rank,
                }
    ordered = sorted(representatives.values(), key=lambda item: item["sample_id"])
    for row in ordered:
        row["exact_text"] = normalize_exact(row["text"])
    return ordered, sample_count


def nearest_neighbors(
    train_matrix: Any, dev_matrix: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    search = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="cosine", n_jobs=-1)
    search.fit(train_matrix)
    distances, indices = search.kneighbors(dev_matrix)
    best_indices = indices[:, 0]
    nearest_scores = 1.0 - distances[:, 0]
    per_dev = [
        {"nearest_train_index": int(index), "nearest_similarity": float(score)}
        for index, score in zip(best_indices, nearest_scores, strict=True)
    ]
    query_counts = {
        str(threshold): int(np.count_nonzero(nearest_scores >= threshold))
        for threshold in THRESHOLDS
    }
    distribution = {
        "nearest_similarity_min": round(float(np.min(nearest_scores)), 6),
        "nearest_similarity_p50": round(float(np.quantile(nearest_scores, 0.50)), 6),
        "nearest_similarity_p90": round(float(np.quantile(nearest_scores, 0.90)), 6),
        "nearest_similarity_max": round(float(np.max(nearest_scores)), 6),
        "dev_conversations_whose_nearest_train_neighbor_reaches_threshold": query_counts,
    }
    return per_dev, distribution


def normalized_turns(text: str) -> list[str]:
    return [normalize_exact(line) for line in text.splitlines() if line.strip()]


def turn_overlap_metrics(
    dev_text: str, train_text: str, train_turn_support: Counter[str]
) -> dict[str, Any]:
    dev_turns = normalized_turns(dev_text)
    train_turns = normalized_turns(train_text)
    dev_counts = Counter(dev_turns)
    train_counts = Counter(train_turns)
    shared_unique = set(dev_counts) & set(train_counts)
    shared_count = sum((dev_counts & train_counts).values())
    union_count = sum((dev_counts | train_counts).values())

    previous = [0] * (len(train_turns) + 1)
    longest_run = 0
    for dev_turn in dev_turns:
        current = [0] * (len(train_turns) + 1)
        for index, train_turn in enumerate(train_turns, start=1):
            if dev_turn == train_turn:
                current[index] = previous[index - 1] + 1
                longest_run = max(longest_run, current[index])
        previous = current

    return {
        "dev_turn_count": len(dev_turns),
        "train_turn_count": len(train_turns),
        "shared_exact_unique_turns": len(shared_unique),
        "shared_exact_turn_occurrences": shared_count,
        "turn_multiset_jaccard": round(shared_count / union_count, 6) if union_count else 0.0,
        "longest_shared_contiguous_turn_run": longest_run,
        "shared_turns_in_one_train_conversation": sum(
            train_turn_support[turn] == 1 for turn in shared_unique
        ),
        "shared_turns_in_at_least_10_train_conversations": sum(
            train_turn_support[turn] >= 10 for turn in shared_unique
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument(
        "--candidate-output",
        required=True,
        type=Path,
        help="Review queue without dialogue text; must be outside the repository",
    )
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[3]
    candidate_path = args.candidate_output.resolve()
    try:
        candidate_path.relative_to(repository_root)
    except ValueError:
        pass
    else:
        raise ValueError("candidate output must remain outside the repository")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("sample manifest has an unexpected source commit")
    if manifest.get("included_splits") != ["train", "dev"]:
        raise ValueError("sample manifest must contain train/dev only")

    train_rows, train_sample_count = load_longest_prefixes(args.train, "train")
    dev_rows, dev_sample_count = load_longest_prefixes(args.dev, "dev")
    expected_rows = manifest.get("split_reports", {})
    if train_sample_count != expected_rows.get("train", {}).get("rows"):
        raise ValueError("train sample count does not match the manifest")
    if dev_sample_count != expected_rows.get("dev", {}).get("rows"):
        raise ValueError("dev sample count does not match the manifest")
    train_texts = [row["text"] for row in train_rows]
    dev_texts = [row["text"] for row in dev_rows]

    exact_train: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(train_rows):
        exact_train[row["exact_text"]].append(index)
    exact_pairs = 0
    exact_dev_conversations = 0
    for row in dev_rows:
        matches = exact_train.get(row["exact_text"], [])
        if matches:
            exact_dev_conversations += 1
            exact_pairs += len(matches)

    vectorizers = {
        "char_3_5gram": TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.90,
            max_features=60_000,
            sublinear_tf=True,
            dtype=np.float32,
        ),
        "word_1_2gram": TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.90,
            max_features=100_000,
            sublinear_tf=True,
            dtype=np.float32,
        ),
    }
    similarity_reports: dict[str, Any] = {}
    neighbor_results: dict[str, list[dict[str, Any]]] = {}
    feature_reports: dict[str, Any] = {}
    for name, vectorizer in vectorizers.items():
        train_matrix = vectorizer.fit_transform(train_texts)
        dev_matrix = vectorizer.transform(dev_texts)
        neighbors, distribution = nearest_neighbors(train_matrix, dev_matrix)
        neighbor_results[name] = neighbors
        similarity_reports[name] = distribution
        feature_reports[name] = {
            "train_vocabulary_size": len(vectorizer.vocabulary_),
            "train_matrix_nonzero_values": int(train_matrix.nnz),
            "dev_matrix_nonzero_values": int(dev_matrix.nnz),
        }

    train_turn_support: Counter[str] = Counter()
    for row in train_rows:
        train_turn_support.update(set(normalized_turns(row["text"])))
    candidate_records = []
    for view_name, neighbors in neighbor_results.items():
        for dev_index, neighbor in enumerate(neighbors):
            if neighbor["nearest_similarity"] < THRESHOLDS[0]:
                continue
            train_index = neighbor["nearest_train_index"]
            candidate_records.append(
                {
                    "retrieval_view": view_name,
                    "dev_sample_id": dev_rows[dev_index]["sample_id"],
                    "train_sample_id": train_rows[train_index]["sample_id"],
                    "cosine_similarity": round(neighbor["nearest_similarity"], 6),
                    "candidate_status": "lexical_retrieval_candidate",
                    **turn_overlap_metrics(
                        dev_rows[dev_index]["text"],
                        train_rows[train_index]["text"],
                        train_turn_support,
                    ),
                }
            )
    candidate_records.sort(
        key=lambda item: (-item["cosine_similarity"], item["dev_sample_id"], item["retrieval_view"])
    )
    unique_candidate_pairs = {
        (item["dev_sample_id"], item["train_sample_id"]) for item in candidate_records
    }

    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    with candidate_path.open("w", encoding="utf-8", newline="\n") as output:
        for record in candidate_records:
            output.write(json.dumps(record, sort_keys=True) + "\n")

    report = {
        "source_commit": SOURCE_COMMIT,
        "source_data_sha256": manifest.get("source_sha256"),
        "source_data_bytes": manifest.get("source_bytes"),
        "input_sample_files": {
            "train_sha256": sha256_file(args.train),
            "dev_sha256": sha256_file(args.dev),
            "manifest_sha256": sha256_file(args.manifest),
        },
        "selection_unit": "one longest observed pre-decision role-tagged prefix per conversation",
        "selection_warning": "These are truncated decision prefixes, not complete conversations; each conversation contributes once.",
        "split_counts": {
            "train_sample_rows": train_sample_count,
            "train_conversation_prefixes": len(train_rows),
            "dev_sample_rows": dev_sample_count,
            "dev_conversation_prefixes": len(dev_rows),
        },
        "exact_normalized_prefix_overlap": {
            "dev_conversations_with_train_match": exact_dev_conversations,
            "matching_train_dev_pairs": exact_pairs,
            "normalization": "Unicode NFKC, casefold, and whitespace collapse",
        },
        "lexical_similarity": similarity_reports,
        "feature_matrices": feature_reports,
        "candidate_queue": {
            "path": str(candidate_path),
            "rows": len(candidate_records),
            "unique_dev_conversations": len(
                {item["dev_sample_id"] for item in candidate_records}
            ),
            "unique_train_dev_pairs": len(unique_candidate_pairs),
            "threshold": THRESHOLDS[0],
            "contents": "stable sample IDs, cosine scores, and turn-overlap counts; no dialogue text",
            "status": "lexical retrieval candidates only; human judgments are recorded separately and candidates are not confirmed duplicates",
        },
        "runtime": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "method_limits": [
            "TF-IDF cosine similarity screens lexical overlap; it is not semantic equivalence.",
            "Thresholds are triage bands, not validated duplicate cutoffs.",
            "A shared customer-support template can be legitimate and does not alone establish split leakage.",
            "The audit uses only train and dev; test is not opened.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
