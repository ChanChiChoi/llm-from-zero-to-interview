#!/usr/bin/env python3
"""Build train/dev next-step examples from decision-time dialogue prefixes.

Dialogue-bearing outputs are written only to the caller-selected output
directory. Test is deliberately excluded from this iteration script.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
ALLOWED_LABELS = {"retrieve_utterance", "take_action"}
SPLITS = ("train", "dev")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_sample_id(
    split: str, convo_id: object, source_turn_index: int, turn_count: object, speaker: str
) -> str:
    identity = json.dumps(
        [SOURCE_COMMIT, split, convo_id, source_turn_index, turn_count, speaker],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def write_split(rows: list[dict], split: str, destination: Path) -> dict:
    label_counts: Counter[str] = Counter()
    speaker_counts: Counter[str] = Counter()
    labels_by_speaker: dict[str, Counter[str]] = {}
    sample_count = 0
    temporary = destination.with_name(destination.name + ".tmp")

    with gzip.open(temporary, "wt", encoding="utf-8", newline="\n") as output:
        for conversation in rows:
            convo_id = conversation.get("convo_id")
            turns = conversation.get("delexed")
            if not isinstance(turns, list):
                raise ValueError(f"{split}: conversation has no delexed turn list")

            history: list[tuple[str, str]] = []
            prior_customer_turn_count = 0
            prior_action_names: list[str] = []
            for turn_index, turn in enumerate(turns):
                if not isinstance(turn, dict):
                    raise ValueError(f"{split}: turn is not an object")
                speaker = turn.get("speaker")
                if speaker in {"agent", "action"}:
                    targets = turn.get("targets")
                    if not isinstance(targets, list) or len(targets) < 2:
                        raise ValueError(f"{split}: decision turn has no next_step target")
                    label = targets[1]
                    if label not in ALLOWED_LABELS:
                        raise ValueError(f"{split}: unexpected raw decision label: {label!r}")
                    if not isinstance(targets[0], str) or not targets[0]:
                        raise ValueError(f"{split}: decision turn has no intent target")
                    gold_action = targets[2] if len(targets) > 2 else None
                    if label == "take_action" and (not isinstance(gold_action, str) or not gold_action):
                        raise ValueError(f"{split}: take_action event has no action label")

                    prior_text = "\n".join(text for _, text in history)
                    role_tagged = "\n".join(
                        f"<{prior_speaker}> {text}" for prior_speaker, text in history
                    )
                    last_speaker = history[-1][0] if history else "empty_context"
                    turn_count = turn.get("turn_count")
                    labels_by_speaker.setdefault(str(speaker), Counter())[label] += 1
                    record = {
                        "sample_id": stable_sample_id(
                            split, convo_id, turn_index, turn_count, str(speaker)
                        ),
                        "split": split,
                        "convo_id": convo_id,
                        "source_turn_index": turn_index,
                        "turn_count": turn_count,
                        "decision_speaker": speaker,
                        "last_context_speaker": last_speaker,
                        "context_turn_count": len(history),
                        "prior_customer_turn_count": prior_customer_turn_count,
                        "prior_action_names": list(prior_action_names),
                        "gold_subflow": targets[0],
                        "gold_next_step": label,
                        "gold_action_label": gold_action,
                        "text_only": prior_text,
                        "role_tagged": role_tagged,
                    }
                    output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    sample_count += 1
                    label_counts[label] += 1
                    speaker_counts[str(speaker)] += 1

                text = turn.get("text", "")
                if not isinstance(text, str):
                    raise ValueError(f"{split}: turn text is not a string")
                history.append((str(speaker or "unknown"), text))
                if speaker == "customer":
                    prior_customer_turn_count += 1
                if speaker == "action":
                    action_targets = turn.get("targets", [])
                    action_name = (
                        action_targets[2]
                        if isinstance(action_targets, list) and len(action_targets) > 2
                        else None
                    )
                    if not isinstance(action_name, str) or not action_name:
                        raise ValueError(f"{split}: action history event has no action target")
                    prior_action_names.append(action_name)

    temporary.replace(destination)
    return {
        "rows": sample_count,
        "label_counts": dict(sorted(label_counts.items())),
        "decision_speaker_counts": dict(sorted(speaker_counts.items())),
        "label_counts_by_decision_speaker": {
            speaker: dict(sorted(counts.items()))
            for speaker, counts in sorted(labels_by_speaker.items())
        },
        "file": destination.name,
        "file_bytes": destination.stat().st_size,
        "file_sha256": sha256_file(destination),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Pinned abcd_v1.1.json.gz")
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Output outside the repository, for example /tmp/book25-decision-samples",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    repository_root = Path(__file__).resolve().parents[3]
    if output_dir == repository_root or repository_root in output_dir.parents:
        raise ValueError("Dialogue-bearing samples must be written outside the repository")
    output_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(args.data, "rt", encoding="utf-8") as source:
        dataset = json.load(source)

    split_reports = {}
    for split in SPLITS:
        if split not in dataset:
            raise ValueError(f"Dataset is missing required split: {split}")
        split_reports[split] = write_split(
            dataset[split], split, output_dir / f"{split}.jsonl.gz"
        )

    manifest = {
        "source_commit": SOURCE_COMMIT,
        "source_file": args.data.name,
        "source_bytes": args.data.stat().st_size,
        "source_sha256": sha256_file(args.data),
        "task": "raw agent/action decision rows; target is targets[1]",
        "additional_supervision": "targets[0] and targets[2] are exported as gold_subflow and gold_action_label for separate routing/action evaluations; neither target is a text feature",
        "input_boundary": "all delexed turns strictly before the current decision turn",
        "customer_context_boundary": "subflow policy baseline only trains/evaluates after at least one customer turn is present in prior history",
        "structured_history": "prior_action_names contains only action targets from earlier completed action turns; it never includes the current target",
        "feature_views": {
            "text_only": "prior turn text with speaker metadata removed",
            "role_tagged": "the same prior turns with explicit speaker markers",
        },
        "included_splits": list(SPLITS),
        "test_policy": "test is intentionally not exported for iterative model selection",
        "split_reports": split_reports,
        "privacy_note": "Dialogue-bearing JSONL files are local derivatives and must stay outside Git.",
    }
    rendered = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (output_dir / "manifest.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
