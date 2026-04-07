from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MinioObjectInfo:
    bucket_name: str
    object_name: str
    etag: str
    version_id: str | None


class MinioModelStorage:
    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        secure: bool = True,
        region: str | None = None,
    ) -> None:
        try:
            from minio import Minio
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "The 'minio' package is not installed. Install project dependencies first."
            ) from error

        self.client = Minio(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            region=region,
        )

    def ensure_bucket(self, bucket_name: str) -> None:
        if not self.client.bucket_exists(bucket_name):
            self.client.make_bucket(bucket_name)

    def upload_file(
        self,
        bucket_name: str,
        source_path: Path,
        object_name: str | None = None,
        content_type: str | None = None,
    ) -> MinioObjectInfo:
        if not source_path.is_file():
            raise FileNotFoundError(f"File does not exist: {source_path}")

        self.ensure_bucket(bucket_name)
        resolved_object_name = object_name or source_path.name
        resolved_content_type = content_type or mimetypes.guess_type(source_path.name)[0] or "application/octet-stream"
        result = self.client.fput_object(
            bucket_name=bucket_name,
            object_name=resolved_object_name,
            file_path=str(source_path),
            content_type=resolved_content_type,
        )
        return MinioObjectInfo(
            bucket_name=bucket_name,
            object_name=resolved_object_name,
            etag=result.etag,
            version_id=result.version_id,
        )

    def upload_directory(
        self,
        bucket_name: str,
        source_dir: Path,
        object_prefix: str = "",
    ) -> list[MinioObjectInfo]:
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {source_dir}")

        normalized_prefix = object_prefix.strip("/")
        uploads: list[MinioObjectInfo] = []

        for source_path in sorted(path for path in source_dir.rglob("*") if path.is_file()):
            relative_path = source_path.relative_to(source_dir).as_posix()
            object_name = relative_path if not normalized_prefix else f"{normalized_prefix}/{relative_path}"
            uploads.append(
                self.upload_file(
                    bucket_name=bucket_name,
                    source_path=source_path,
                    object_name=object_name,
                )
            )

        return uploads

    def upload_model(
        self,
        bucket_name: str,
        model_path: Path,
        object_name: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> MinioObjectInfo:
        return self.upload_file(
            bucket_name=bucket_name,
            source_path=model_path,
            object_name=object_name,
            content_type=content_type,
        )

    def download_model(
        self,
        bucket_name: str,
        object_name: str,
        destination_path: Path,
    ) -> Path:
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        self.client.fget_object(
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=str(destination_path),
        )
        return destination_path
