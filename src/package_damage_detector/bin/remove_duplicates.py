from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_HASH_SIZE = 8
DEFAULT_DISTANCE_THRESHOLD = 6


@dataclass(frozen=True)
class ImageEntry:
    path: Path
    sha256: str
    dhash: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove exact and near-duplicate images from a directory."
    )
    parser.add_argument("images_dir", type=Path, help="Directory with images.")
    parser.add_argument(
        "--distance-threshold",
        type=int,
        default=DEFAULT_DISTANCE_THRESHOLD,
        help=(
            "Maximum Hamming distance between dHashes to treat images as duplicates. "
            f"Default: {DEFAULT_DISTANCE_THRESHOLD}"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print duplicates without deleting files.",
    )
    return parser.parse_args()


def compute_sha256(image_path: Path) -> str:
    hasher = hashlib.sha256()
    with image_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image_path: Path, hash_size: int = DEFAULT_HASH_SIZE) -> int:
    with Image.open(image_path) as image:
        grayscale = ImageOps.exif_transpose(image).convert("L")
        resized = grayscale.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)

    pixels = list(resized.getdata())
    difference_bits: list[str] = []

    for row in range(hash_size):
        row_offset = row * (hash_size + 1)
        for column in range(hash_size):
            left_pixel = pixels[row_offset + column]
            right_pixel = pixels[row_offset + column + 1]
            difference_bits.append("1" if left_pixel > right_pixel else "0")

    return int("".join(difference_bits), 2)


def hamming_distance(left_hash: int, right_hash: int) -> int:
    return (left_hash ^ right_hash).bit_count()


def collect_images(images_dir: Path) -> list[ImageEntry]:
    image_paths = sorted(
        path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    entries: list[ImageEntry] = []

    for image_path in image_paths:
        entries.append(
            ImageEntry(
                path=image_path,
                sha256=compute_sha256(image_path),
                dhash=compute_dhash(image_path),
            )
        )

    return entries


def find_duplicates(
    image_entries: list[ImageEntry], distance_threshold: int
) -> list[tuple[Path, Path, str]]:
    duplicates: list[tuple[Path, Path, str]] = []
    kept_entries: list[ImageEntry] = []
    seen_sha256: dict[str, Path] = {}

    for entry in image_entries:
        exact_match = seen_sha256.get(entry.sha256)
        if exact_match is not None:
            duplicates.append((entry.path, exact_match, "exact"))
            continue

        near_duplicate_reference: Path | None = None
        for kept_entry in kept_entries:
            if hamming_distance(entry.dhash, kept_entry.dhash) <= distance_threshold:
                near_duplicate_reference = kept_entry.path
                break

        if near_duplicate_reference is not None:
            duplicates.append((entry.path, near_duplicate_reference, "near"))
            continue

        kept_entries.append(entry)
        seen_sha256[entry.sha256] = entry.path

    return duplicates


def main() -> None:
    args = parse_args()
    images_dir = args.images_dir

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {images_dir}")

    image_entries = collect_images(images_dir)
    if not image_entries:
        print(f"No supported images found in: {images_dir}")
        return

    duplicates = find_duplicates(image_entries, distance_threshold=args.distance_threshold)

    print(f"images_dir: {images_dir}")
    print(f"images: {len(image_entries)}")
    print(f"duplicates: {len(duplicates)}")

    if not duplicates:
        return

    for duplicate_path, reference_path, duplicate_type in duplicates:
        print(f"{duplicate_type}: remove {duplicate_path} keep {reference_path}")
        if not args.dry_run:
            duplicate_path.unlink()


if __name__ == "__main__":
    main()
