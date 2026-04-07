from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    relative_path: str
    sha256: str
    storage_path: str


@dataclass(frozen=True)
class LabelStudioSyncPlan:
    image_paths: list[Path]
    unique_images_count: int
    existing_tasks_count: int
    task_payloads: list[dict]


class LabelStudioClient:
    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self._auth_header_value: str | None = None

    def _request_access_token(self) -> str:
        url = f"{self.base_url}/api/token/refresh"
        request = urllib.request.Request(url=url, method="POST")
        body = json.dumps({"refresh": self.token}).encode("utf-8")
        request.add_header("Content-Type", "application/json")

        try:
            with urllib.request.urlopen(request, data=body) as response:
                response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            error_body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Label Studio token refresh failed: {error.code} {error.reason}\n{error_body}"
            ) from error

        payload = json.loads(response_body)
        access_token = payload.get("access")
        if not isinstance(access_token, str) or not access_token:
            raise RuntimeError("Label Studio token refresh did not return an access token.")

        return access_token

    def _get_auth_header_value(self) -> str:
        if self._auth_header_value is not None:
            return self._auth_header_value

        if self.token.count(".") == 2:
            access_token = self._request_access_token()
            self._auth_header_value = f"Bearer {access_token}"
        else:
            self._auth_header_value = f"Token {self.token}"

        return self._auth_header_value

    def request(
        self,
        method: str,
        path: str,
        payload: dict | list | None = None,
        query: str | None = None,
    ) -> dict | list:
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{query}"

        request = urllib.request.Request(url=url, method=method)
        request.add_header("Authorization", self._get_auth_header_value())

        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            request.add_header("Content-Type", "application/json")

        try:
            with urllib.request.urlopen(request, data=body) as response:
                response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            error_body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Label Studio API request failed: {error.code} {error.reason}\n{error_body}"
            ) from error

        if not response_body:
            return {}

        return json.loads(response_body)

    def download_binary(
        self,
        path: str,
        destination_path: Path,
        query: str | None = None,
    ) -> Path:
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{query}"

        request = urllib.request.Request(url=url, method="GET")
        request.add_header("Authorization", self._get_auth_header_value())

        destination_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with urllib.request.urlopen(request) as response:
                destination_path.write_bytes(response.read())
        except urllib.error.HTTPError as error:
            error_body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Label Studio API request failed: {error.code} {error.reason}\n{error_body}"
            ) from error

        return destination_path

    def list_project_tasks(self, project_id: int) -> list[dict]:
        tasks: list[dict] = []
        page = 1

        while True:
            response = self.request(
                "GET",
                "/api/tasks",
                query=f"project={project_id}&page={page}&page_size=100",
            )
            if not isinstance(response, dict):
                raise RuntimeError("Unexpected Label Studio tasks response format.")

            page_tasks = response.get("tasks") or response.get("results") or []
            if not isinstance(page_tasks, list):
                raise RuntimeError("Unexpected Label Studio tasks payload.")

            tasks.extend(page_tasks)

            next_page = response.get("next")
            if not next_page or not page_tasks:
                break
            page += 1

        return tasks

    def import_tasks(self, project_id: int, task_payloads: list[dict]) -> dict | list:
        return self.request(
            "POST",
            f"/api/projects/{project_id}/import",
            payload=task_payloads,
        )

    def create_project_export_snapshot(
        self,
        project_id: int,
        download_all_tasks: bool = True,
    ) -> dict:
        payload: dict = {}
        if not download_all_tasks:
            payload["task_filter_options"] = {
                "annotated": "only",
                "finished": "only",
                "only_with_annotations": True,
            }
        response = self.request(
            "POST",
            f"/api/projects/{project_id}/exports/",
            payload=payload,
        )
        if not isinstance(response, dict):
            raise RuntimeError("Unexpected Label Studio export snapshot response format.")
        return response

    def get_project_export_snapshot(self, project_id: int, export_id: int) -> dict:
        response = self.request(
            "GET",
            f"/api/projects/{project_id}/exports/{export_id}",
        )
        if not isinstance(response, dict):
            raise RuntimeError("Unexpected Label Studio export snapshot status format.")
        return response

    def convert_project_export_snapshot(
        self,
        project_id: int,
        export_id: int,
        export_type: str,
        download_resources: bool = True,
    ) -> dict:
        response = self.request(
            "POST",
            f"/api/projects/{project_id}/exports/{export_id}/convert",
            payload={
                "export_type": export_type,
                "download_resources": download_resources,
            },
        )
        if not isinstance(response, dict):
            raise RuntimeError("Unexpected Label Studio export conversion response format.")
        return response

    def download_project_export(
        self,
        project_id: int,
        destination_path: Path,
        export_type: str = "YOLO",
        download_all_tasks: bool = True,
        download_resources: bool = True,
        timeout_seconds: int = 300,
        poll_interval_seconds: float = 1.0,
    ) -> Path:
        export_snapshot = self.create_project_export_snapshot(
            project_id=project_id,
            download_all_tasks=download_all_tasks,
        )
        export_id = export_snapshot.get("id")
        if not isinstance(export_id, int):
            raise RuntimeError("Label Studio export snapshot response did not include an id.")

        start_time = time.monotonic()
        while True:
            snapshot_status = self.get_project_export_snapshot(project_id, export_id)
            status = snapshot_status.get("status")
            if status == "completed":
                break
            if status == "failed":
                raise RuntimeError(f"Label Studio export snapshot failed: {snapshot_status}")
            if time.monotonic() - start_time > timeout_seconds:
                raise TimeoutError(
                    f"Timed out waiting for Label Studio export snapshot {export_id}."
                )
            time.sleep(poll_interval_seconds)

        conversion = self.convert_project_export_snapshot(
            project_id=project_id,
            export_id=export_id,
            export_type=export_type,
            download_resources=download_resources,
        )
        converted_format_id = conversion.get("converted_format")

        start_time = time.monotonic()
        while True:
            snapshot_status = self.get_project_export_snapshot(project_id, export_id)
            converted_formats = snapshot_status.get("converted_formats") or []
            converted_format = None
            if isinstance(converted_formats, list):
                for candidate in converted_formats:
                    if not isinstance(candidate, dict):
                        continue
                    if converted_format_id is not None and candidate.get("id") == converted_format_id:
                        converted_format = candidate
                        break
                    if candidate.get("export_type") == export_type:
                        converted_format = candidate
                        break

            status = converted_format.get("status") if isinstance(converted_format, dict) else None
            if status == "completed":
                break
            if status == "failed":
                raise RuntimeError(
                    f"Label Studio export conversion failed for {export_type}: {snapshot_status}"
                )
            if time.monotonic() - start_time > timeout_seconds:
                raise TimeoutError(
                    f"Timed out waiting for Label Studio export conversion {export_id} ({export_type})."
                )
            time.sleep(poll_interval_seconds)

        query = urllib.parse.urlencode({"exportType": export_type})
        return self.download_binary(
            path=f"/api/projects/{project_id}/exports/{export_id}/download",
            destination_path=destination_path,
            query=query,
        )

    def collect_images(self, images_dir: Path) -> list[Path]:
        image_paths: list[Path] = []

        for image_path in sorted(images_dir.rglob("*")):
            if (
                image_path.is_file()
                and image_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ):
                image_paths.append(image_path)

        return image_paths

    def compute_sha256(self, image_path: Path) -> str:
        digest = hashlib.sha256()
        with image_path.open("rb") as image_file:
            while chunk := image_file.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    def build_image_records(self, image_paths: list[Path], base_path: Path) -> list[ImageRecord]:
        seen_hashes: set[str] = set()
        image_records: list[ImageRecord] = []

        for image_path in image_paths:
            relative_path = image_path.relative_to(base_path).as_posix()
            sha256 = self.compute_sha256(image_path)
            if sha256 in seen_hashes:
                continue

            seen_hashes.add(sha256)
            suffix = image_path.suffix.lower() or ".jpg"
            storage_path = f"{sha256}{suffix}"
            image_records.append(
                ImageRecord(
                    path=image_path,
                    relative_path=relative_path,
                    sha256=sha256,
                    storage_path=storage_path,
                )
            )

        return image_records

    def build_existing_keys(self, tasks: list[dict]) -> set[str]:
        existing_keys: set[str] = set()

        for task in tasks:
            if not isinstance(task, dict):
                continue

            external_id = task.get("external_id")
            if isinstance(external_id, str) and external_id:
                existing_keys.add(external_id)

            data = task.get("data")
            if not isinstance(data, dict):
                continue

            image_url = data.get("image")
            if isinstance(image_url, str) and image_url:
                existing_keys.add(image_url)

        return existing_keys

    def build_image_url_tasks(
        self,
        image_records: list[ImageRecord],
        url_prefix: str,
        existing_keys: set[str],
    ) -> list[dict]:
        task_payloads: list[dict] = []
        normalized_prefix = url_prefix.rstrip("/") + "/"

        for image_record in image_records:
            image_url = normalized_prefix + urllib.parse.quote(image_record.storage_path, safe="/")
            external_id = image_record.sha256

            if external_id in existing_keys or image_url in existing_keys:
                continue

            task_payloads.append(
                {
                    "data": {"image": image_url},
                    "external_id": external_id,
                    "meta": {
                        "relative_path": image_record.relative_path,
                        "sha256": image_record.sha256,
                    },
                }
            )

        return task_payloads

    def plan_image_url_sync(
        self,
        project_id: int,
        images_dir: Path,
        base_path: Path,
        url_prefix: str,
    ) -> LabelStudioSyncPlan:
        image_paths = self.collect_images(images_dir)
        image_records = self.build_image_records(image_paths, base_path)
        existing_tasks = self.list_project_tasks(project_id)
        existing_keys = self.build_existing_keys(existing_tasks)
        task_payloads = self.build_image_url_tasks(
            image_records=image_records,
            url_prefix=url_prefix,
            existing_keys=existing_keys,
        )
        return LabelStudioSyncPlan(
            image_paths=image_paths,
            unique_images_count=len(image_records),
            existing_tasks_count=len(existing_tasks),
            task_payloads=task_payloads,
        )
