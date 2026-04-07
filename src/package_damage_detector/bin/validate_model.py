from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from package_damage_detector.bin.train_model import LABEL_STUDIO_EXPORT_TYPE, find_export_root
from package_damage_detector.label_studio import LabelStudioClient
from package_damage_detector.model_inference import (
    DEFAULT_DAMAGE_CLASS_NAME,
    DEFAULT_IMAGE_SIZE,
    run_damage_inference,
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(
        description="Run a sanity-check for a MinIO model against annotated tasks from Label Studio."
    )
    parser.add_argument("--label-studio-url", required=True, help="Label Studio base URL.")
    parser.add_argument("--label-studio-token", required=True, help="Label Studio API token.")
    parser.add_argument("--label-studio-project-id", type=int, required=True, help="Label Studio project ID.")
    parser.add_argument("--minio-endpoint", required=True, help="MinIO endpoint, for example localhost:9000.")
    parser.add_argument("--minio-access-key", required=True, help="MinIO access key.")
    parser.add_argument("--minio-secret-key", required=True, help="MinIO secret key.")
    parser.add_argument("--minio-bucket", required=True, help="MinIO bucket that stores the model.")
    parser.add_argument(
        "--model-object-name",
        required=True,
        help="Object name of the model checkpoint in MinIO, for example smoke-train/best.pt.",
    )
    parser.add_argument(
        "--minio-secure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use HTTPS when talking to MinIO. Default: true",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help=f"Input image size passed to YOLO. Default: {DEFAULT_IMAGE_SIZE}",
    )
    parser.add_argument(
        "--damage-class-name",
        default=DEFAULT_DAMAGE_CLASS_NAME,
        help=f"Single damage class name expected in the model. Default: {DEFAULT_DAMAGE_CLASS_NAME}",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold used for the quick pass/fail sanity check. Default: 0.5",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=project_root / ".workdir",
        help="Temporary working directory for downloaded model and exported dataset.",
    )
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def split_exported_dataset(export_root: Path) -> tuple[list[Path], list[Path]]:
    images_dir = export_root / "images"
    labels_dir = export_root / "labels"

    image_paths = sorted(path for path in images_dir.rglob("*") if path.is_file())
    if not image_paths:
        raise RuntimeError(f"No images found in exported dataset: {images_dir}")

    positive_paths: list[Path] = []
    negative_paths: list[Path] = []

    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if label_path.is_file() and label_path.read_text(encoding="utf-8").strip():
            positive_paths.append(image_path)
        else:
            negative_paths.append(image_path)

    if not positive_paths:
        raise RuntimeError("No positive annotated images found in Label Studio export.")
    if not negative_paths:
        raise RuntimeError(
            "No negative annotated images found in Label Studio export. "
            "Mark some completed tasks without damage boxes to validate false positives."
        )

    return positive_paths, negative_paths


def score_images(image_paths: list[Path], args: argparse.Namespace) -> list[float]:
    scores: list[float] = []
    for image_path in image_paths:
        scores.append(
            run_damage_inference(
                image_source=str(image_path),
                endpoint=args.minio_endpoint,
                access_key=args.minio_access_key,
                secret_key=args.minio_secret_key,
                bucket_name=args.minio_bucket,
                object_name=args.model_object_name,
                imgsz=args.imgsz,
                damage_class_name=args.damage_class_name,
                secure=args.minio_secure,
                work_dir=args.work_dir,
            )
        )
    return scores


def main() -> None:
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    label_studio = LabelStudioClient(
        base_url=args.label_studio_url,
        token=args.label_studio_token,
    )

    with tempfile.TemporaryDirectory(dir=args.work_dir) as temp_dir_name:
        workspace_dir = Path(temp_dir_name)
        export_zip_path = workspace_dir / "label_studio_export.zip"
        export_dir = workspace_dir / "label_studio_export"

        label_studio.download_project_export(
            project_id=args.label_studio_project_id,
            destination_path=export_zip_path,
            export_type=LABEL_STUDIO_EXPORT_TYPE,
            download_all_tasks=False,
            download_resources=True,
        )

        with zipfile.ZipFile(export_zip_path) as export_zip:
            export_zip.extractall(export_dir)

        export_root = find_export_root(export_dir)
        positive_paths, negative_paths = split_exported_dataset(export_root)
        positive_scores = score_images(positive_paths, args)
        negative_scores = score_images(negative_paths, args)

    true_positive_count = sum(score >= args.threshold for score in positive_scores)
    true_negative_count = sum(score < args.threshold for score in negative_scores)
    total_count = len(positive_scores) + len(negative_scores)
    sanity_accuracy = (true_positive_count + true_negative_count) / total_count

    print(
        json.dumps(
            {
                "label_studio_project_id": args.label_studio_project_id,
                "model_bucket": args.minio_bucket,
                "model_object_name": args.model_object_name,
                "positive_count": len(positive_scores),
                "negative_count": len(negative_scores),
                "positive_mean_probability": mean(positive_scores),
                "negative_mean_probability": mean(negative_scores),
                "threshold": args.threshold,
                "true_positive_count": true_positive_count,
                "true_negative_count": true_negative_count,
                "sanity_accuracy": sanity_accuracy,
            }
        )
    )


if __name__ == "__main__":
    main()
