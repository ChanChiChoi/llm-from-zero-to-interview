from __future__ import annotations

import hashlib
import json
from pathlib import Path

from bank_routing.data import MANIFEST_PATH, PROJECT_ROOT


CATALOG_PATH = PROJECT_ROOT / "configs" / "intent-catalog.json"


def compute_catalog_version(catalog: dict) -> str:
    content = {key: value for key, value in catalog.items() if key != "catalog_version"}
    canonical = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"banking77-{catalog['source_revision'][:8]}-intent-{content_hash}"


def build_catalog(manifest: dict, previous: dict | None = None) -> dict:
    audit = manifest["audit"]
    raw_train = audit["splits"]["official_train_raw"]
    class_counts = raw_train["class_counts"]
    expected_count = audit["expected_intent_count"]
    if len(class_counts) != expected_count:
        raise ValueError(
            f"Manifest has {len(class_counts)} intents; expected {expected_count}."
        )

    previous_intents = {
        item.get("intent_id"): item
        for item in (previous or {}).get("intents", [])
        if isinstance(item, dict) and isinstance(item.get("intent_id"), str)
    }
    same_source_revision = (
        previous is not None
        and previous.get("dataset") == manifest["dataset"]
        and previous.get("source_revision") == manifest["upstream_revision"]
    )
    review_fields = (
        "business_definition",
        "include_criteria",
        "exclude_criteria",
        "nearby_intents",
        "business_owner",
        "approval_status",
    )
    intents = []
    active_labels = set(class_counts)
    for source_label, train_examples in sorted(class_counts.items()):
        if not isinstance(source_label, str) or not source_label:
            raise ValueError(f"Invalid source intent label: {source_label!r}.")
        if not isinstance(train_examples, int) or train_examples <= 0:
            raise ValueError(f"Invalid training count for {source_label!r}.")
        entry = {
            "intent_id": source_label,
            "source_label": source_label,
            "official_train_examples": train_examples,
            "source_status": "active",
            "business_definition": None,
            "include_criteria": [],
            "exclude_criteria": [],
            "nearby_intents": [],
            "business_owner": None,
            "approval_status": "pending_business_review",
        }
        old_entry = previous_intents.get(source_label)
        if same_source_revision and isinstance(old_entry, dict):
            entry.update({key: old_entry[key] for key in review_fields if key in old_entry})
        intents.append(entry)

    for old_label, old_entry in sorted(previous_intents.items()):
        if old_label in active_labels:
            continue
        retired_entry = {
            key: old_entry[key]
            for key in (
                "intent_id",
                "source_label",
                "official_train_examples",
                *review_fields,
            )
            if key in old_entry
        }
        retired_entry["source_status"] = "retired"
        intents.append(retired_entry)
    intents.sort(key=lambda item: item["intent_id"])

    revision = manifest["upstream_revision"]
    catalog = {
        "schema_version": 1,
        "dataset": manifest["dataset"],
        "source_revision": revision,
        "source_train_sha256": manifest["source_files"]["train.csv"]["sha256"],
        "intent_id_policy": "Use the source category string as the project intent_id.",
        "intents": intents,
    }
    catalog["catalog_version"] = compute_catalog_version(catalog)
    return catalog


def write_catalog(catalog: dict) -> None:
    temporary_path = CATALOG_PATH.with_suffix(CATALOG_PATH.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(CATALOG_PATH)


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    previous = json.loads(CATALOG_PATH.read_text(encoding="utf-8")) if CATALOG_PATH.exists() else None
    catalog = build_catalog(manifest, previous)
    write_catalog(catalog)
    pending = sum(
        item["approval_status"] != "approved" for item in catalog["intents"]
    )
    retired = sum(item["source_status"] == "retired" for item in catalog["intents"])
    print(f"Catalog: {CATALOG_PATH.relative_to(PROJECT_ROOT)}")
    print(
        f"Version: {catalog['catalog_version']}; intents={len(catalog['intents'])}; "
        f"pending_business_review={pending}; retired={retired}"
    )


if __name__ == "__main__":
    main()
