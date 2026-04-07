from __future__ import annotations

import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from ultralytics import YOLO

from package_damage_detector.minio_storage import MinioModelStorage

DEFAULT_IMAGE_SIZE = 640
DEFAULT_DAMAGE_CLASS_NAME = "damage"


def is_http_url(path_or_url: str) -> bool:
    parsed = urllib.parse.urlparse(path_or_url)
    return parsed.scheme in {"http", "https"}


def download_remote_image(image_url: str, destination_path: Path) -> Path:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(image_url) as response:
        destination_path.write_bytes(response.read())
    return destination_path


def resolve_image_source(image_source: str, workspace_dir: Path) -> Path:
    if is_http_url(image_source):
        parsed = urllib.parse.urlparse(image_source)
        suffix = Path(parsed.path).suffix or ".jpg"
        destination_path = workspace_dir / f"input{suffix}"
        return download_remote_image(image_source, destination_path)

    image_path = Path(image_source).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    return image_path


def load_model_from_minio(
    endpoint: str,
    access_key: str,
    secret_key: str,
    bucket_name: str,
    object_name: str,
    workspace_dir: Path,
    secure: bool = True,
) -> YOLO:
    storage = MinioModelStorage(
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        secure=secure,
    )
    model_path = workspace_dir / "model.pt"
    storage.download_model(
        bucket_name=bucket_name,
        object_name=object_name,
        destination_path=model_path,
    )
    return YOLO(str(model_path))


def resolve_damage_class_id(model: YOLO, damage_class_name: str) -> int:
    names = getattr(model.model, "names", None) or getattr(model, "names", None)
    if isinstance(names, dict):
        for class_id, class_name in names.items():
            if class_name == damage_class_name:
                return int(class_id)
    if isinstance(names, list):
        for class_id, class_name in enumerate(names):
            if class_name == damage_class_name:
                return class_id
    if names in ({0: damage_class_name}, [damage_class_name], None):
        return 0
    raise RuntimeError(
        f"Could not find class '{damage_class_name}' in model names: {names}"
    )


def predict_damage_probability(
    model: YOLO,
    image_path: Path,
    imgsz: int,
    damage_class_id: int,
) -> float:
    results = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        verbose=False,
    )
    if not results:
        return 0.0

    boxes = results[0].boxes
    if boxes is None or boxes.cls is None or boxes.conf is None:
        return 0.0

    damage_probability = 0.0
    classes = boxes.cls.tolist()
    confidences = boxes.conf.tolist()
    for class_id, confidence in zip(classes, confidences, strict=False):
        if int(class_id) == damage_class_id:
            damage_probability = max(damage_probability, float(confidence))

    return damage_probability


def run_damage_inference(
    image_source: str,
    endpoint: str,
    access_key: str,
    secret_key: str,
    bucket_name: str,
    object_name: str,
    imgsz: int = DEFAULT_IMAGE_SIZE,
    damage_class_name: str = DEFAULT_DAMAGE_CLASS_NAME,
    secure: bool = True,
    work_dir: Path | None = None,
) -> float:
    resolved_work_dir = (work_dir or Path.cwd() / ".workdir").resolve()
    resolved_work_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=resolved_work_dir) as temp_dir_name:
        workspace_dir = Path(temp_dir_name)
        image_path = resolve_image_source(image_source, workspace_dir)
        model = load_model_from_minio(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            bucket_name=bucket_name,
            object_name=object_name,
            workspace_dir=workspace_dir,
            secure=secure,
        )
        damage_class_id = resolve_damage_class_id(
            model=model,
            damage_class_name=damage_class_name,
        )
        return predict_damage_probability(
            model=model,
            image_path=image_path,
            imgsz=imgsz,
            damage_class_id=damage_class_id,
        )
