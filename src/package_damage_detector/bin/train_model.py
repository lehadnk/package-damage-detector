from __future__ import annotations

import argparse
import random
import shutil
import tempfile
import zipfile
from pathlib import Path

from ultralytics import YOLO

from package_damage_detector.label_studio import LabelStudioClient
from package_damage_detector.minio_storage import MinioModelStorage

LABEL_STUDIO_EXPORT_TYPE = "YOLO_WITH_IMAGES"


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(
        description=(
            "Download a YOLO dataset export from Label Studio, train a model, "
            "and upload the resulting checkpoint to MinIO."
        )
    )
    parser.add_argument("--label-studio-url", required=True, help="Label Studio base URL.")
    parser.add_argument("--label-studio-token", required=True, help="Label Studio API token.")
    parser.add_argument("--label-studio-project-id", type=int, required=True, help="Label Studio project ID.")
    parser.add_argument(
        "--init-source",
        choices=("scratch", "minio"),
        default="scratch",
        help="Initialize training from a base model or a checkpoint stored in MinIO.",
    )
    parser.add_argument(
        "--base-model",
        default="yolov8n.pt",
        help="Ultralytics model file or config used when --init-source=scratch.",
    )
    parser.add_argument("--minio-endpoint", required=True, help="MinIO endpoint, for example localhost:9000.")
    parser.add_argument("--minio-access-key", required=True, help="MinIO access key.")
    parser.add_argument("--minio-secret-key", required=True, help="MinIO secret key.")
    parser.add_argument("--minio-bucket", required=True, help="MinIO bucket for checkpoints.")
    parser.add_argument(
        "--minio-secure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use HTTPS when talking to MinIO. Default: true",
    )
    parser.add_argument(
        "--source-object-name",
        help="Source checkpoint object name in MinIO. Required when --init-source=minio.",
    )
    parser.add_argument(
        "--destination-object-name",
        help="Destination object name for the new best checkpoint in MinIO.",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size.")
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Train split fraction used to split the exported Label Studio dataset. Default: 0.8",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for dataset splitting.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=project_root / "runs",
        help="Directory where Ultralytics stores training outputs.",
    )
    parser.add_argument(
        "--run-name",
        default="detect",
        help="Ultralytics run name and default MinIO destination prefix.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=project_root / ".workdir",
        help="Temporary working directory for exports, prepared datasets, and downloaded checkpoints.",
    )
    return parser.parse_args()


def find_export_root(extracted_dir: Path) -> Path:
    for candidate in [extracted_dir, *sorted(extracted_dir.rglob("*"))]:
        if not candidate.is_dir():
            continue
        if (
            (candidate / "images").is_dir()
            and (candidate / "labels").is_dir()
            and (candidate / "classes.txt").is_file()
        ):
            return candidate

    raise FileNotFoundError(
        f"Could not find YOLO export root with images/, labels/, and classes.txt in: {extracted_dir}"
    )


def prepare_yolo_dataset(
    export_root: Path,
    destination_dir: Path,
    train_split: float,
    seed: int,
) -> Path:
    if not 0 < train_split < 1:
        raise ValueError("--train-split must be between 0 and 1.")

    source_images_dir = export_root / "images"
    source_labels_dir = export_root / "labels"
    classes_path = export_root / "classes.txt"

    destination_images_train = destination_dir / "images" / "train"
    destination_images_val = destination_dir / "images" / "val"
    destination_labels_train = destination_dir / "labels" / "train"
    destination_labels_val = destination_dir / "labels" / "val"

    destination_images_train.mkdir(parents=True, exist_ok=True)
    destination_images_val.mkdir(parents=True, exist_ok=True)
    destination_labels_train.mkdir(parents=True, exist_ok=True)
    destination_labels_val.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(path for path in source_images_dir.rglob("*") if path.is_file())
    if not image_paths:
        available_entries = [
            path.relative_to(export_root).as_posix()
            for path in sorted(export_root.rglob("*"))
            if path.is_file()
        ]
        has_yolo_labels_only = bool(available_entries) and all(
            entry == "classes.txt"
            or entry == "notes.json"
            or entry.startswith("labels/")
            for entry in available_entries
        )
        if has_yolo_labels_only:
            raise RuntimeError(
                f"No images found in exported dataset: {source_images_dir}\n"
                "Label Studio returned a labels-only YOLO export. Use export type "
                f"'{LABEL_STUDIO_EXPORT_TYPE}'.\n"
                f"Export files: {available_entries}"
            )
        raise RuntimeError(
            f"No images found in exported dataset: {source_images_dir}\n"
            f"Export files: {available_entries}"
        )

    label_paths = sorted(path for path in source_labels_dir.rglob("*.txt") if path.is_file())
    label_index = {label_path.stem: label_path for label_path in label_paths}

    rng = random.Random(seed)
    rng.shuffle(image_paths)

    split_index = int(len(image_paths) * train_split)
    train_images = image_paths[:split_index]
    val_images = image_paths[split_index:]

    if not train_images or not val_images:
        raise RuntimeError(
            "Dataset split produced an empty train or val set. Adjust --train-split or add more data."
        )

    for subset_name, subset_images in (("train", train_images), ("val", val_images)):
        destination_images_dir = destination_dir / "images" / subset_name
        destination_labels_dir = destination_dir / "labels" / subset_name

        for image_path in subset_images:
            shutil.copy2(image_path, destination_images_dir / image_path.name)

            label_path = label_index.get(image_path.stem)
            destination_label_path = destination_labels_dir / f"{image_path.stem}.txt"
            if label_path and label_path.is_file():
                shutil.copy2(label_path, destination_label_path)
            else:
                destination_label_path.write_text("", encoding="ascii")

    class_names = [
        line.strip()
        for line in classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not class_names:
        raise RuntimeError(f"No class names found in: {classes_path}")

    dataset_yaml_path = destination_dir / "dataset.yaml"
    dataset_yaml_lines = [
        f"path: {destination_dir}",
        "",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    dataset_yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(class_names))
    dataset_yaml_lines.append("")
    dataset_yaml_path.write_text("\n".join(dataset_yaml_lines), encoding="utf-8")
    return dataset_yaml_path


def resolve_initial_model(
    args: argparse.Namespace,
    storage: MinioModelStorage,
    workspace_dir: Path,
) -> Path | str:
    if args.init_source == "scratch":
        return args.base_model

    if not args.source_object_name:
        raise ValueError("--source-object-name is required when --init-source=minio.")

    checkpoint_path = workspace_dir / "source_checkpoint.pt"
    return storage.download_model(
        bucket_name=args.minio_bucket,
        object_name=args.source_object_name,
        destination_path=checkpoint_path,
    )


def resolve_best_checkpoint_path(model: YOLO) -> Path:
    trainer = getattr(model, "trainer", None)
    if trainer is None:
        raise RuntimeError("Ultralytics trainer is not available after training.")

    best_path = getattr(trainer, "best", None)
    if best_path:
        return Path(best_path)

    save_dir = getattr(trainer, "save_dir", None)
    if save_dir:
        candidate = Path(save_dir) / "weights" / "best.pt"
        if candidate.is_file():
            return candidate

    raise FileNotFoundError("Could not locate best.pt after training.")


def main() -> None:
    args = parse_args()
    label_studio = LabelStudioClient(
        base_url=args.label_studio_url,
        token=args.label_studio_token,
    )
    model_storage = MinioModelStorage(
        endpoint=args.minio_endpoint,
        access_key=args.minio_access_key,
        secret_key=args.minio_secret_key,
        secure=args.minio_secure,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=args.work_dir) as temp_dir_name:
        workspace_dir = Path(temp_dir_name)
        export_zip_path = workspace_dir / "label_studio_export.zip"
        export_dir = workspace_dir / "label_studio_export"
        prepared_dataset_dir = workspace_dir / "dataset_prepared"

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
        dataset_yaml_path = prepare_yolo_dataset(
            export_root=export_root,
            destination_dir=prepared_dataset_dir,
            train_split=args.train_split,
            seed=args.seed,
        )
        initial_model = resolve_initial_model(args, model_storage, workspace_dir)

        model = YOLO(str(initial_model))
        model.train(
            data=str(dataset_yaml_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            project=str(args.runs_dir),
            name=args.run_name,
        )

        best_checkpoint_path = resolve_best_checkpoint_path(model)
        destination_object_name = (
            args.destination_object_name or f"{args.run_name}/best.pt"
        )
        upload_result = model_storage.upload_model(
            bucket_name=args.minio_bucket,
            model_path=best_checkpoint_path,
            object_name=destination_object_name,
        )

    print(f"dataset_yaml: {dataset_yaml_path}")
    print(f"best_checkpoint: {best_checkpoint_path}")
    print(f"minio_bucket: {upload_result.bucket_name}")
    print(f"minio_object: {upload_result.object_name}")
    print(f"minio_etag: {upload_result.etag}")


if __name__ == "__main__":
    main()
