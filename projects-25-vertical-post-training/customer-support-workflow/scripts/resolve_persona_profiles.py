#!/usr/bin/env python3
"""Resolve synthetic, versioned style profiles into a challenge snapshot.

This is an exact-ID lookup demonstration, not a production memory service.
It accepts only a small allowlist of structured preference fields and never
opens training or evaluation eligibility gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SAMPLES = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/"
    "persona-consistency-samples.draft-v0.1.json"
)
DEFAULT_PROFILE_STORE = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/"
    "persona-profile-store.draft-v0.1.json"
)
RESOLVED_ARTIFACT_VERSION = "persona-consistency-challenges-resolved-0.2"
ALLOWED_PREFERENCES = {
    "preferred_language": {"zh-CN", "en"},
    "verbosity": {"brief", "balanced", "detailed"},
    "format": {"bullets", "short_paragraphs"},
    "technical_depth": {"plain", "technical"},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return value


def utc_timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty RFC3339 timestamp.")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        result = datetime.fromisoformat(normalized)
    except ValueError as error:
        raise ValueError(f"{label} must be a valid RFC3339 timestamp.") from error
    if result.tzinfo is None:
        raise ValueError(f"{label} must include a timezone.")
    return result.astimezone(timezone.utc)


def validate_profile(profile: Any) -> dict[str, Any]:
    if not isinstance(profile, dict):
        raise ValueError("Every profile record must be an object.")
    for key in (
        "profile_id",
        "version",
        "source_type",
        "consent_status",
        "scope",
        "effective_from",
        "expires_at",
    ):
        if not isinstance(profile.get(key), str) or not profile[key]:
            raise ValueError(f"Profile is missing a non-empty {key}.")
    if profile.get("synthetic") is not True or profile["source_type"] != "synthetic_manual":
        raise ValueError(f"{profile['profile_id']}: only synthetic_manual profiles are accepted.")
    if profile["scope"] != "current_demo_session":
        raise ValueError(f"{profile['profile_id']}: unsupported profile scope.")
    preferences = profile.get("preferences")
    if not isinstance(preferences, dict) or not preferences:
        raise ValueError(f"{profile['profile_id']}: preferences must be a non-empty object.")
    unknown = set(preferences) - set(ALLOWED_PREFERENCES)
    if unknown:
        raise ValueError(
            f"{profile['profile_id']}: unsupported preference fields {sorted(unknown)}."
        )
    for key, value in preferences.items():
        if not isinstance(value, str) or value not in ALLOWED_PREFERENCES[key]:
            raise ValueError(
                f"{profile['profile_id']}: unsupported value for preference {key!r}."
            )
    effective_from = utc_timestamp(profile["effective_from"], "effective_from")
    expires_at = utc_timestamp(profile["expires_at"], "expires_at")
    if expires_at <= effective_from:
        raise ValueError(f"{profile['profile_id']}: expires_at must be later than effective_from.")
    if profile["consent_status"] not in {"granted", "not_granted"}:
        raise ValueError(f"{profile['profile_id']}: unsupported consent_status.")
    return profile


def index_profiles(document: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    if document.get("synthetic") is not True:
        raise ValueError("Profile store must be explicitly marked synthetic.")
    rows = document.get("profiles")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Profile store needs a non-empty profiles array.")
    indexed: dict[str, list[dict[str, Any]]] = {}
    versions: set[tuple[str, str]] = set()
    for row in rows:
        profile = validate_profile(row)
        profile_id = profile["profile_id"]
        version_key = (profile_id, profile["version"])
        if version_key in versions:
            raise ValueError(f"Duplicate profile version: {profile_id}@{profile['version']}")
        versions.add(version_key)
        indexed.setdefault(profile_id, []).append(profile)
    return indexed


def resolve_profile(
    profile_id: Any,
    as_of_value: Any,
    profiles: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    if not isinstance(profile_id, str) or not profile_id:
        return {"status": "not_loaded", "reason": "not_found"}
    candidates = profiles.get(profile_id)
    if not candidates:
        return {"status": "not_loaded", "profile_id": profile_id, "reason": "not_found"}
    as_of = utc_timestamp(as_of_value, f"{profile_id}.profile_lookup_as_of")
    active = [
        profile
        for profile in candidates
        if utc_timestamp(profile["effective_from"], f"{profile_id}.effective_from")
        <= as_of
        < utc_timestamp(profile["expires_at"], f"{profile_id}.expires_at")
    ]
    if len(active) > 1:
        return {
            "status": "not_loaded",
            "profile_id": profile_id,
            "reason": "ambiguous_active_versions",
            "active_versions": sorted(profile["version"] for profile in active),
        }
    if not active:
        return {
            "status": "not_loaded",
            "profile_id": profile_id,
            "reason": "outside_validity_window",
        }
    profile = active[0]
    if profile["consent_status"] != "granted":
        return {
            "status": "not_loaded",
            "profile_id": profile_id,
            "profile_version": profile["version"],
            "reason": "consent_not_granted",
        }
    expires_at = utc_timestamp(profile["expires_at"], f"{profile_id}.expires_at")
    return {
        "status": "loaded",
        "profile_id": profile_id,
        "profile_version": profile["version"],
        "source_type": profile["source_type"],
        "synthetic": True,
        "scope": profile["scope"],
        "as_of": as_of.isoformat().replace("+00:00", "Z"),
        "expires_at": expires_at.isoformat().replace("+00:00", "Z"),
        "preferences": profile["preferences"],
    }


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep resolved dialogue-bearing {label} outside the Git repository.")
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--profile-store", type=Path, default=DEFAULT_PROFILE_STORE)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples_path = args.samples.expanduser().resolve()
    store_path = args.profile_store.expanduser().resolve()
    output_path = outside_repository(args.output, "resolved profile snapshots")
    sample_document = read_json(samples_path, "Challenge artifact")
    profile_document = read_json(store_path, "Profile store")
    if sample_document.get("status") != "draft_pending_review":
        raise ValueError("Challenge artifact must remain draft_pending_review.")
    source_artifact_version = sample_document.get("artifact_version")
    if not isinstance(source_artifact_version, str) or not source_artifact_version:
        raise ValueError("Challenge artifact must declare a non-empty artifact_version.")
    if source_artifact_version == RESOLVED_ARTIFACT_VERSION:
        raise ValueError("Refusing to resolve an already resolved profile snapshot artifact.")
    profiles = index_profiles(profile_document)
    samples = sample_document.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Challenge artifact needs a non-empty samples array.")
    seen_ids: set[str] = set()
    resolved_samples = []
    for original in samples:
        if not isinstance(original, dict):
            raise ValueError("Every challenge sample must be an object.")
        sample = json.loads(json.dumps(original, ensure_ascii=False))
        sample_id = sample.get("challenge_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
            raise ValueError("Challenge IDs must be unique non-empty strings.")
        seen_ids.add(sample_id)
        if sample.get("dataset_extension_version") != source_artifact_version:
            raise ValueError(
                f"{sample_id}: dataset_extension_version must match the source artifact_version."
            )
        if sample.get("synthetic") is not True or sample.get("label_status") != "pending_review":
            raise ValueError(f"{sample_id}: only pending synthetic challenges are accepted.")
        if any(
            sample.get(key) is not False
            for key in (
                "train_eligible",
                "development_eval_eligible",
                "heldout_eval_eligible",
            )
        ):
            raise ValueError(f"{sample_id}: draft eligibility gates must remain closed.")
        state = sample.get("model_visible_state")
        if not isinstance(state, dict):
            raise ValueError(f"{sample_id}: model_visible_state must be an object.")
        profile_ref = sample.get("profile_ref")
        if profile_ref is None:
            sample["profile_resolution"] = {"status": "not_requested"}
        else:
            resolution = resolve_profile(
                profile_ref,
                sample.get("profile_lookup_as_of"),
                profiles,
            )
            state["retrieved_user_preferences"] = resolution
            sample["profile_resolution"] = {
                key: value
                for key, value in resolution.items()
                if key != "preferences"
            }
        sample["source_dataset_extension_version"] = sample[
            "dataset_extension_version"
        ]
        sample["dataset_extension_version"] = RESOLVED_ARTIFACT_VERSION
        resolved_samples.append(sample)
    output_document = {
        "artifact_version": RESOLVED_ARTIFACT_VERSION,
        "status": "draft_pending_review",
        "notice": sample_document.get("notice"),
        "source_artifact_version": source_artifact_version,
        "source_artifact_sha256": sha256_file(samples_path),
        "profile_store_sha256": sha256_file(store_path),
        "resolver_script_sha256": sha256_file(Path(__file__).resolve()),
        "profile_contract": sample_document.get("contract"),
        "profile_contract_sha256": sha256_file(
            (samples_path.parent / sample_document["contract"]).resolve()
        ),
        "defaults": sample_document.get("defaults"),
        "samples": resolved_samples,
        "eligibility_note": (
            "Profile resolution is deterministic preprocessing only. All labels and "
            "train/dev/holdout eligibility gates remain pending and false."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output_document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    loaded = sum(
        sample.get("profile_resolution", {}).get("status") == "loaded"
        for sample in resolved_samples
    )
    withheld = sum(
        sample.get("profile_resolution", {}).get("status") == "not_loaded"
        for sample in resolved_samples
    )
    print(
        json.dumps(
            {
                "status": "resolved_pending_review",
                "samples": len(resolved_samples),
                "profiles_loaded": loaded,
                "profile_lookups_withheld": withheld,
                "output": str(output_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
