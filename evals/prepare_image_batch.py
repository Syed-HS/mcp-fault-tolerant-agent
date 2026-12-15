from __future__ import annotations

import argparse
import csv
import random
import shutil
import zipfile
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def collect_images_from_dir(source_dir: Path) -> list[Path]:
    files = [
        p for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    files.sort()
    return files


def extract_zip_to_temp(zip_path: Path, temp_dir: Path) -> Path:
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(temp_dir)
    return temp_dir


def prepare_batch(
    source_path: Path,
    dest_dir: Path,
    manifest_path: Path,
    count: int = 90,
    seed: int = 42,
    clean_dest: bool = True,
) -> None:
    if not (80 <= count <= 100):
        raise ValueError("Target count should be between 80 and 100 images.")

    temp_extract_dir = Path("data/.tmp_archive_extract")
    scan_root = source_path

    try:
        if source_path.is_file() and source_path.suffix.lower() == ".zip":
            scan_root = extract_zip_to_temp(source_path, temp_extract_dir)
        elif not source_path.exists():
            raise FileNotFoundError(f"Source path not found: {source_path}")

        candidates = collect_images_from_dir(scan_root)
        if len(candidates) < 80:
            raise RuntimeError(
                f"Found only {len(candidates)} images in {source_path}; need at least 80."
            )

        actual_count = min(count, len(candidates))
        rng = random.Random(seed)
        selected = sorted(rng.sample(candidates, actual_count))

        if clean_dest and dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, str]] = []
        for idx, src_img in enumerate(selected, start=1):
            parent_tag = src_img.parent.name.replace(" ", "_")
            safe_name = f"img_{idx:03d}_{parent_tag}_{src_img.stem}{src_img.suffix.lower()}"
            dst_img = dest_dir / safe_name
            shutil.copy2(src_img, dst_img)

            inferred_label = ""
            if src_img.parent != scan_root and parent_tag.lower() not in {
                "images",
                "img",
                "train",
                "test",
                "val",
                "validation",
                "archive",
            }:
                inferred_label = src_img.parent.name

            rows.append(
                {
                    "image_id": f"img_{idx:03d}",
                    "file_path": dst_img.as_posix(),
                    "expected_label": inferred_label,
                    "source_rel_path": str(src_img.relative_to(scan_root)),
                }
            )

        with manifest_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["image_id", "file_path", "expected_label", "source_rel_path"],
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"Extracted {len(rows)} images into: {dest_dir}")
        print(f"Wrote manifest to:          {manifest_path}")

    finally:
        if temp_extract_dir.exists():
            shutil.rmtree(temp_extract_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract 80-100 images for batch eval.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(r"C:\Users\Shah\Downloads\archive"),
        help="Path to archive folder or .zip file",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/images_batch"),
        help="Destination folder inside this project",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("evals/image_batch_manifest.csv"),
        help="Output CSV manifest path",
    )
    parser.add_argument("--count", type=int, default=90, help="Number of images (80-100)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    prepare_batch(
        source_path=args.source,
        dest_dir=args.dest,
        manifest_path=args.manifest,
        count=args.count,
        seed=args.seed,
    )
