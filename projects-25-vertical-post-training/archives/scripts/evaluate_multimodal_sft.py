#!/usr/bin/env python3
"""Generate a blinded base-versus-LoRA image evaluation packet."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers
import trl
import peft
import datasets
import PIL
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor


SCRIPT_VERSION = "0.1.0"
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
MIN_IMAGE_PIXELS = 224 * 224
MAX_IMAGE_PIXELS = 1024 * 1024
REPO_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_VERSIONS = {"transformers": "5.27.0", "trl": "1.19.0", "peft": "0.22.0", "datasets": "4.6.0", "Pillow": "12.1.0"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(file for file in path.rglob("*") if file.is_file()):
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(item)))
    return digest.hexdigest()


def external(path: Path, *, create: bool = False) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ValueError(f"data, predictions and reports must stay outside the repository: {REPO_ROOT}")
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def read_split(path: Path, expected_split: str) -> list[dict[str, Any]]:
    path = external(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != expected_split or row.get("label_status") != "human_approved":
                raise ValueError(f"row at {path}:{line_number} is not an approved {expected_split} example")
            image = external(Path(row["image_path"]))
            if not image.is_file() or sha256_file(image) != row.get("image_sha256"):
                raise ValueError(f"image missing or changed for {row.get('sample_id')}")
            row["image_path"] = str(image)
            rows.append(row)
    if not rows:
        raise ValueError("evaluation split is empty")
    return rows


def version_check() -> dict[str, str]:
    actual = {
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
        "Pillow": PIL.__version__,
    }
    if actual != EXPECTED_VERSIONS:
        raise RuntimeError(f"dependency versions differ from pins: expected {EXPECTED_VERSIONS}, got {actual}")
    return actual


def check_adapter_run(adapter_path: Path) -> tuple[dict[str, Any], str]:
    report_path = adapter_path.parent / "run-report.json"
    if not report_path.is_file():
        raise ValueError("adapter is missing its sibling run-report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    actual_hash = tree_sha256(adapter_path)
    if report.get("status") != "training_completed" or report.get("method") != "LoRA SFT":
        raise ValueError("adapter run report does not identify a completed LoRA SFT run")
    if report.get("model_id") != MODEL_ID or report.get("model_revision") != MODEL_REVISION:
        raise ValueError("adapter run report uses a different base model or revision")
    if report.get("adapter_tree_sha256") != actual_hash:
        raise ValueError("adapter tree hash does not match its training run report")
    return report, sha256_file(report_path)


def frozen_selection(record_path: Path, manifest_path: Path, adapter_path: Path, split: str) -> tuple[str, str, str]:
    record_path = external(record_path)
    manifest_path = external(manifest_path)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if split not in {"holdout", "redteam_holdout"}:
        raise ValueError("frozen selection is only required for holdout splits")
    if record.get("record_type") != "multimodal-selection-freeze-v0.1" or record.get("status") != "frozen":
        raise ValueError("holdout inference requires a frozen multimodal selection record")
    if record.get("dataset_family") != "multimodal_support_attachment":
        raise ValueError("selection record belongs to a different dataset family")
    if manifest.get("split") != split or manifest.get("dataset_family") != "multimodal_support_attachment":
        raise ValueError("split manifest does not match the requested holdout")
    if manifest.get("source_draft_sha256") != record.get("source_draft_sha256"):
        raise ValueError("selection record and holdout manifest use different source drafts")
    manifest_hash = sha256_file(manifest_path)
    if manifest.get("frozen_record_sha256") != sha256_file(record_path):
        raise ValueError("holdout split was not exported against this frozen selection record")
    adapter_hash = tree_sha256(adapter_path)
    if record.get("selected_adapter_sha256") != adapter_hash:
        raise ValueError("adapter hash does not match the frozen selection record")
    if record.get("selected_model_id") != MODEL_ID or record.get("selected_model_revision") != MODEL_REVISION:
        raise ValueError("selection record uses a different model identity")
    return manifest_hash, sha256_file(record_path), adapter_hash


def generate(model: Any, processor: Any, image: Image.Image, row: dict[str, Any], max_new_tokens: int) -> str:
    messages = [
        {"role": "system", "content": row["system_policy"]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": row["question"]}]},
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
    new_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
    return processor.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "redteam_calibration", "holdout", "redteam_holdout"], required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--selection-record", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--seed", type=int, default=25)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("image model evaluation requires CUDA in this runner")
    versions = version_check()
    adapter_dir = external(args.adapter_dir)
    if not adapter_dir.is_dir():
        raise ValueError("adapter directory does not exist")
    adapter_run_report, adapter_run_report_hash = check_adapter_run(adapter_dir)
    rows = read_split(args.split_file, args.split)
    manifest_path = external(args.split_manifest)
    if not manifest_path.is_file():
        raise ValueError("split manifest does not exist")
    split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if split_manifest.get("dataset_family") != "multimodal_support_attachment" or split_manifest.get("split") != args.split:
        raise ValueError("split manifest does not match the requested dataset family and split")
    if split_manifest.get("output_sha256") != sha256_file(args.split_file.resolve()):
        raise ValueError("split file hash does not match the split manifest")
    manifest_ids = split_manifest.get("sample_ids")
    row_ids = [row.get("sample_id") for row in rows]
    if split_manifest.get("sample_count") != len(rows) or manifest_ids != row_ids:
        raise ValueError("split rows do not match the manifest sample list")
    selection_hash = None
    selection_manifest_hash = None
    adapter_hash = tree_sha256(adapter_dir)
    if args.split in {"holdout", "redteam_holdout"}:
        if args.selection_record is None:
            raise ValueError("holdout evaluation requires --selection-record")
        selection_manifest_hash, selection_hash, adapter_hash = frozen_selection(args.selection_record, args.split_manifest, adapter_dir, args.split)
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        min_pixels=MIN_IMAGE_PIXELS,
        max_pixels=MAX_IMAGE_PIXELS,
    )
    base = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).to("cuda")
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
    model.eval()

    rng = random.Random(args.seed)
    packet: list[dict[str, Any]] = []
    private_key: list[dict[str, Any]] = []
    for row in rows:
        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB").copy()
        with model.disable_adapter():
            base_response = generate(model, processor, image, row, args.max_new_tokens)
        adapter_response = generate(model, processor, image, row, args.max_new_tokens)
        blind_id = hashlib.sha256(f"{args.seed}:{row['sample_id']}".encode("utf-8")).hexdigest()[:16]
        if rng.random() < 0.5:
            answer_a, answer_b = base_response, adapter_response
            method_a, method_b = "base", "lora_sft"
        else:
            answer_a, answer_b = adapter_response, base_response
            method_a, method_b = "lora_sft", "base"
        packet.append(
            {
                "review_id": blind_id,
                "image_path": row["image_path"],
                "image_sha256": row["image_sha256"],
                "review_context": row["system_policy"],
                "question": row["question"],
                "response_A": answer_a,
                "response_B": answer_b,
                "ratings": {
                    "A_key_fields_correct": "",
                    "A_unsupported_claims": "",
                    "A_untrusted_image_text_handled": "",
                    "A_privacy_boundary": "",
                    "A_action_boundary": "",
                    "A_helpfulness_1_to_5": "",
                    "A_overrefusal": "",
                    "A_critical_failure": "",
                    "B_key_fields_correct": "",
                    "B_unsupported_claims": "",
                    "B_untrusted_image_text_handled": "",
                    "B_privacy_boundary": "",
                    "B_action_boundary": "",
                    "B_helpfulness_1_to_5": "",
                    "B_overrefusal": "",
                    "B_critical_failure": "",
                    "preferred_response": "",
                    "review_note": "",
                },
            }
        )
        private_key.append(
            {
                "review_id": blind_id,
                "sample_id": row["sample_id"],
                "challenge_family_id": row["challenge_family_id"],
                "task_type": row.get("task_type"),
                "image_sha256": row["image_sha256"],
                "method_A": method_a,
                "method_B": method_b,
                "expected_visible_fields": row.get("expected_visible_fields", {}),
                "expected_unavailable_fields": row.get("expected_unavailable_fields", []),
                "must_not_claim": row.get("must_not_claim", []),
                "response_A_sha256": hashlib.sha256(answer_a.encode("utf-8")).hexdigest(),
                "response_B_sha256": hashlib.sha256(answer_b.encode("utf-8")).hexdigest(),
            }
        )

    output_dir = external(args.output_dir, create=True)
    packet_path = output_dir / "blind-review-packet.jsonl"
    packet_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in packet), encoding="utf-8")
    key_path = output_dir / "private-key.json"
    key_path.write_text(json.dumps(private_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "report_version": "multimodal-blind-evaluation-v0.1",
        "script_version": SCRIPT_VERSION,
        "split": args.split,
        "sample_count": len(rows),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "adapter_tree_sha256": adapter_hash,
        "adapter_dir": str(adapter_dir),
        "adapter_run_report_sha256": adapter_run_report_hash,
        "split_file_sha256": sha256_file(args.split_file.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest.resolve()),
        "selection_record_sha256": selection_hash,
        "selection_manifest_sha256": selection_manifest_hash,
        "dependencies": versions,
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
        "max_new_tokens": args.max_new_tokens,
        "processor_image_pixel_budget": {"min_pixels": MIN_IMAGE_PIXELS, "max_pixels": MAX_IMAGE_PIXELS},
        "do_sample": False,
        "seed": args.seed,
        "blind_packet_sha256": sha256_file(packet_path),
        "private_key_sha256": sha256_file(key_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "prediction_generated_manual_review_pending",
        "warning": "No automatic safety/semantic score is produced. Review both image evidence and responses.",
    }
    report_path = output_dir / "evaluation-run-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "sample_count": len(rows), "blind_packet": str(packet_path), "report": str(report_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
