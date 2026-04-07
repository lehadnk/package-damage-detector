from __future__ import annotations

import argparse
import json
from pathlib import Path

from package_damage_detector.model_inference import (
    DEFAULT_DAMAGE_CLASS_NAME,
    DEFAULT_IMAGE_SIZE,
    run_damage_inference,
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(
        description=(
            "Download a YOLO model from MinIO, run inference on a local or remote image, "
            "and print the probability of the single 'damage' label."
        )
    )
    parser.add_argument("--image", required=True, help="Local file path or HTTP(S) URL of the image to score.")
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
        "--work-dir",
        type=Path,
        default=project_root / ".workdir",
        help="Temporary working directory for downloaded model and remote images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    damage_probability = run_damage_inference(
        image_source=args.image,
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
    print(
        json.dumps(
            {
                "image": args.image,
                "model_bucket": args.minio_bucket,
                "model_object_name": args.model_object_name,
                "imgsz": args.imgsz,
                "damage_probability": damage_probability,
            }
        )
    )


if __name__ == "__main__":
    main()
