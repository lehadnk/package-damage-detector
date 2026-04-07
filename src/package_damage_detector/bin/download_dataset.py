from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from icrawler.builtin import BingImageCrawler

DEFAULT_DAMAGED_IMAGES_COUNT = 150
DEFAULT_UNDAMAGED_IMAGES_COUNT = 200
DAMAGED_QUERIES = [
    "damaged parcel",
    "damaged package",
    "damaged box",
    "damaged carton",
]
UNDAMAGED_QUERIES = [
    "delivery package photo",
    "delivery package box photo",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download damaged and undamaged package images."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Base directory where damaged_boxes and boxes folders will be created. Default: current directory",
    )
    parser.add_argument(
        "--damaged-count",
        type=int,
        default=DEFAULT_DAMAGED_IMAGES_COUNT,
        help=f"Number of damaged package images to download. Default: {DEFAULT_DAMAGED_IMAGES_COUNT}",
    )
    parser.add_argument(
        "--undamaged-count",
        type=int,
        default=DEFAULT_UNDAMAGED_IMAGES_COUNT,
        help=f"Number of undamaged package images to download. Default: {DEFAULT_UNDAMAGED_IMAGES_COUNT}",
    )
    return parser.parse_args()


def download_images(search_queries: list[str], output_dir: Path, target_count: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    temp_root_dir = output_dir / "_tmp"
    temp_root_dir.mkdir(parents=True, exist_ok=True)

    images_per_query = int(target_count / len(search_queries))

    for query_index, search_query in enumerate(search_queries):
        query_temp_dir = temp_root_dir / f"query_{query_index}"
        query_temp_dir.mkdir(parents=True, exist_ok=True)

        crawler = BingImageCrawler(storage={"root_dir": str(query_temp_dir)})
        crawler.crawl(keyword=search_query, max_num=images_per_query)

    image_extensions = (".jpg", ".jpeg", ".png", ".webp")
    saved_images_count = 0

    for query_dir in sorted(temp_root_dir.iterdir()):
        if not query_dir.is_dir():
            continue

        for source_file in sorted(query_dir.iterdir()):
            if not source_file.is_file():
                continue
            if source_file.suffix.lower() not in image_extensions:
                continue
            if saved_images_count >= target_count:
                break

            destination_file = output_dir / f"{saved_images_count:06d}.jpg"
            shutil.move(str(source_file), str(destination_file))
            saved_images_count += 1

        if saved_images_count >= target_count:
            break

    shutil.rmtree(temp_root_dir)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir

    download_images(
        search_queries=DAMAGED_QUERIES,
        output_dir=output_dir / "damaged_boxes",
        target_count=args.damaged_count,
    )
    download_images(
        search_queries=UNDAMAGED_QUERIES,
        output_dir=output_dir / "boxes",
        target_count=args.undamaged_count,
    )


if __name__ == "__main__":
    main()
