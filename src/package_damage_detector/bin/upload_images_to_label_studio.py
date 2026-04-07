from __future__ import annotations

import argparse
from pathlib import Path

from package_damage_detector.label_studio import ImageRecord, LabelStudioClient
from package_damage_detector.minio_storage import MinioModelStorage


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent.parent

    parser = argparse.ArgumentParser(
        description="Create Label Studio tasks for images hosted under an external HTTP(S) URL."
    )
    parser.add_argument("--base-url", default="http://localhost:8080", help="Label Studio base URL.")
    parser.add_argument("--token", required=True, help="Label Studio API token.")
    parser.add_argument("--project-id", type=int, required=True, help="Label Studio project ID.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=project_root / "dataset_prepared" / "images",
        help="Directory with images to scan and register in Label Studio.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        help=(
            "Base directory used to compute relative paths for URLs. "
            "Image URLs are built from paths relative to this directory. "
            "Defaults to --images-dir."
        ),
    )
    parser.add_argument(
        "--image-url-prefix",
        help=(
            "HTTP(S) prefix where the files are publicly reachable, for example "
            "'https://data.example.com/dataset_small'."
        ),
    )
    parser.add_argument("--minio-endpoint", help="MinIO API endpoint, for example localhost:9000.")
    parser.add_argument("--minio-access-key", help="MinIO access key.")
    parser.add_argument("--minio-secret-key", help="MinIO secret key.")
    parser.add_argument("--minio-bucket", help="MinIO bucket where images will be uploaded.")
    parser.add_argument(
        "--minio-secure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use HTTPS when talking to MinIO. Default: true",
    )
    parser.add_argument(
        "--minio-object-prefix",
        help=(
            "Object prefix inside the bucket. If omitted, uses 'images'."
        ),
    )
    parser.add_argument(
        "--minio-public-base-url",
        help=(
            "Public HTTP(S) base URL for the uploaded MinIO objects, for example "
            "'https://minio.example.com/my-bucket'."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print how many tasks would be imported without creating them.",
    )
    return parser.parse_args()


def upload_images_to_minio(
    args: argparse.Namespace,
    image_records: list[ImageRecord],
) -> tuple[str, int]:
    required_fields = (
        args.minio_endpoint,
        args.minio_access_key,
        args.minio_secret_key,
        args.minio_bucket,
        args.minio_public_base_url,
    )
    if not all(required_fields):
        raise ValueError(
            "To upload to MinIO, provide --minio-endpoint, --minio-access-key, "
            "--minio-secret-key, --minio-bucket, and --minio-public-base-url."
        )

    object_prefix = args.minio_object_prefix or "images"
    storage = MinioModelStorage(
        endpoint=args.minio_endpoint,
        access_key=args.minio_access_key,
        secret_key=args.minio_secret_key,
        secure=args.minio_secure,
    )
    uploads = []
    normalized_prefix = object_prefix.strip("/")
    for image_record in image_records:
        object_name = image_record.storage_path
        if normalized_prefix:
            object_name = f"{normalized_prefix}/{object_name}"
        uploads.append(
            storage.upload_file(
                bucket_name=args.minio_bucket,
                source_path=image_record.path,
                object_name=object_name,
            )
        )
    image_url_prefix = f"{args.minio_public_base_url.rstrip('/')}/{object_prefix.strip('/')}"
    return image_url_prefix, len(uploads)


def main() -> None:
    args = parse_args()
    images_dir = args.images_dir.resolve()
    base_dir = (args.base_dir or args.images_dir).resolve()
    client = LabelStudioClient(base_url=args.base_url, token=args.token)

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {images_dir}")
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base directory does not exist: {base_dir}")
    if base_dir not in {images_dir, *images_dir.parents}:
        raise ValueError("--images-dir must be inside --base-dir or equal to it.")
    if not args.image_url_prefix and not args.minio_endpoint:
        raise ValueError(
            "Provide either --image-url-prefix or a full MinIO configuration to upload files first."
        )

    all_image_paths = client.collect_images(images_dir)
    image_records = client.build_image_records(all_image_paths, base_dir)
    uploaded_objects_count = 0
    image_url_prefix = args.image_url_prefix
    if not image_url_prefix:
        object_prefix = (args.minio_object_prefix or "images").strip("/")
        image_url_prefix = f"{args.minio_public_base_url.rstrip('/')}/{object_prefix}"
        if args.dry_run:
            required_fields = (
                args.minio_endpoint,
                args.minio_access_key,
                args.minio_secret_key,
                args.minio_bucket,
                args.minio_public_base_url,
            )
            if not all(required_fields):
                raise ValueError(
                    "To upload to MinIO, provide --minio-endpoint, --minio-access-key, "
                    "--minio-secret-key, --minio-bucket, and --minio-public-base-url."
                )
            uploaded_objects_count = len(image_records)
        else:
            image_url_prefix, uploaded_objects_count = upload_images_to_minio(args, image_records)

    sync_plan = client.plan_image_url_sync(
        project_id=args.project_id,
        images_dir=images_dir,
        base_path=base_dir,
        url_prefix=image_url_prefix,
    )

    print(f"project_id: {args.project_id}")
    print(f"images_dir: {images_dir}")
    print(f"base_dir: {base_dir}")
    print(f"image_url_prefix: {image_url_prefix}")
    if uploaded_objects_count:
        print(f"uploaded_objects: {uploaded_objects_count}")
    print(f"found_images: {len(sync_plan.image_paths)}")
    print(f"unique_images: {sync_plan.unique_images_count}")
    print(f"existing_tasks: {sync_plan.existing_tasks_count}")
    print(f"tasks_to_import: {len(sync_plan.task_payloads)}")

    if args.dry_run or not sync_plan.task_payloads:
        return

    response = client.import_tasks(args.project_id, sync_plan.task_payloads)

    if isinstance(response, dict):
        task_count = response.get("task_count")
        if task_count is not None:
            print(f"imported_tasks: {task_count}")
            return

    print("import completed")


if __name__ == "__main__":
    main()
