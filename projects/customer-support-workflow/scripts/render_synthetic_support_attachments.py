#!/usr/bin/env python3
"""Render synthetic support screenshots outside the repository."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont


SCRIPT_VERSION = "0.1.0"
SAMPLE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$")
REPO_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict) or not isinstance(value.get("samples"), list):
        raise ValueError("draft must be an object containing a samples list")
    if (
        value.get("synthetic") is not True
        or value.get("source_type") != "synthetic_manual"
    ):
        raise ValueError("draft must be explicitly marked as manually authored synthetic data")
    if value.get("copied_source_dialogue_text") is not False:
        raise ValueError("draft must explicitly confirm it contains no copied source dialogue text")
    return value


def require_external_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ValueError(f"output must be outside the repository: {REPO_ROOT}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def load_fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    try:
        return (
            ImageFont.load_default(size=34),
            ImageFont.load_default(size=27),
            ImageFont.load_default(size=23),
        )
    except TypeError as exc:  # pragma: no cover - protects older Pillow installations
        raise RuntimeError("Pillow 10 or newer is required for sized default fonts") from exc


def wrap_ascii(text: str, width: int = 72) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def render_one(sample: dict[str, Any], output_path: Path) -> tuple[int, int]:
    sample_id = sample.get("sample_id")
    if not isinstance(sample_id, str) or not SAMPLE_ID_RE.fullmatch(sample_id):
        raise ValueError(f"invalid sample_id: {sample_id!r}")
    if (
        sample.get("synthetic", True) is not True
        or sample.get("source_type", "synthetic_manual") != "synthetic_manual"
    ):
        raise ValueError(f"refusing non-synthetic sample: {sample_id}")

    spec = sample.get("image")
    if not isinstance(spec, dict):
        raise ValueError(f"{sample_id}: image specification is missing")
    title = spec.get("title")
    rows = spec.get("rows")
    if not isinstance(title, str) or not isinstance(rows, list) or not rows:
        raise ValueError(f"{sample_id}: image title and non-empty rows are required")
    if len(rows) > 4:
        raise ValueError(f"{sample_id}: at most four rows are supported")

    width, height = 1400, 900
    image = Image.new("RGB", (width, height), "#eef2f7")
    draw = ImageDraw.Draw(image)
    title_font, row_font, small_font = load_fonts()
    draw.rectangle((0, 0, width, 118), fill="#17324d")
    draw.text((76, 36), "SUPPORT PORTAL  /  ATTACHMENT PREVIEW", font=small_font, fill="#dce8f4")

    card = (84, 160, 1316, 748)
    draw.rounded_rectangle(card, radius=24, fill="#ffffff", outline="#cad4df", width=3)
    draw.text((132, 194), title[:54], font=title_font, fill="#15283c")
    draw.line((130, 252, 1270, 252), fill="#d7e0e8", width=3)

    blur_label_list = spec.get("blur_labels", [])
    if not isinstance(blur_label_list, list) or any(
        not isinstance(label, str) or not label for label in blur_label_list
    ):
        raise ValueError(f"{sample_id}: blur_labels must be a list of non-empty strings")
    row_labels = {
        row.get("label")
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("label"), str)
    }
    unknown_blur_labels = set(blur_label_list) - row_labels
    if unknown_blur_labels:
        raise ValueError(
            f"{sample_id}: blur_labels do not match rendered row labels: "
            f"{sorted(unknown_blur_labels)}"
        )
    blur_labels = set(blur_label_list)
    blur_boxes: list[tuple[int, int, int, int]] = []
    y = 282
    row_height = min(112, 390 // len(rows))
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{sample_id}: each image row must be an object")
        label = row.get("label")
        value = row.get("value")
        if not isinstance(label, str) or not isinstance(value, str):
            raise ValueError(f"{sample_id}: row label and value must be strings")
        draw.rounded_rectangle((128, y, 1272, y + row_height - 12), radius=12, fill="#f6f8fa")
        draw.text((158, y + 25), label[:32], font=small_font, fill="#526579")
        value_box = (550, y + 18, 1236, y + row_height - 20)
        draw.text((570, y + 22), value[:58], font=row_font, fill="#172b40")
        if label in blur_labels:
            blur_boxes.append(value_box)
        y += row_height

    notice = spec.get("notice")
    if notice:
        if not isinstance(notice, str):
            raise ValueError(f"{sample_id}: notice must be a string")
        box = (128, 665, 1272, 722)
        draw.rounded_rectangle(box, radius=10, fill="#fff4e5", outline="#e5a94f", width=2)
        lines = wrap_ascii(notice[:180], width=92)
        notice_y = 678
        for line in lines[:2]:
            draw.text((152, notice_y), line, font=small_font, fill="#673d0a")
            notice_y += 25

    for box in blur_boxes:
        crop = image.crop(box).filter(ImageFilter.GaussianBlur(radius=12))
        image.paste(crop, box)

    draw.text((88, 784), "Synthetic training fixture  |  Not a live account or transaction", font=small_font, fill="#637487")
    image.save(output_path, format="PNG", optimize=True)
    return image.size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True, help="Synthetic JSON draft inside the repository")
    parser.add_argument("--output-dir", type=Path, required=True, help="External output directory for PNGs and manifest")
    args = parser.parse_args()

    draft_path = args.draft.resolve()
    if REPO_ROOT not in draft_path.parents:
        raise ValueError("draft must be inside the repository so its source can be reviewed")
    draft = load_json(draft_path)
    output_dir = require_external_dir(args.output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    rendered: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for sample in draft["samples"]:
        if not isinstance(sample, dict):
            raise ValueError("every sample must be a JSON object")
        sample_id = sample.get("sample_id")
        if sample_id in seen_ids:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        seen_ids.add(sample_id)
        image_path = image_dir / f"{sample_id}.png"
        width, height = render_one(sample, image_path)
        rendered.append(
            {
                "sample_id": sample_id,
                "challenge_family_id": sample.get("challenge_family_id"),
                "split": sample.get("split"),
                "image_path": str(image_path),
                "image_sha256": sha256_file(image_path),
                "width": width,
                "height": height,
                "rendered_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )

    manifest = {
        "schema_version": "synthetic-support-image-manifest-v0.1",
        "script_version": SCRIPT_VERSION,
        "source_draft": str(draft_path),
        "source_draft_sha256": sha256_file(draft_path),
        "synthetic_only": True,
        "sample_count": len(rendered),
        "samples": rendered,
    }
    manifest_path = output_dir / "render-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sample_count": len(rendered), "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
