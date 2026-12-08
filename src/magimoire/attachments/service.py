"""Durable attachment admission for encoded image and file uploads.

Python-native port of dsh's ``admitEncodedImages`` plus the batch limits from
``AttachmentStore.saveImages``. Encoded uploads are validated and committed
before they enter a session log; only durable references reach the model.
When ``root`` (or ``storage_dir``) is configured, committed blobs and metadata
are persisted atomically to disk and survive restarts.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from animas import Service

MAX_IMAGES_PER_BATCH = 10
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_BATCH_BYTES = 20 * 1024 * 1024
MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})

_EXT_BY_MEDIA: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


class AttachmentError(Exception):
    """Refused upload with a stable machine code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class AttachmentRef:
    """Durable reference written into a content block."""

    id: str
    mediaType: str
    size: int


def decode_canonical_base64(data: str) -> bytes:
    """Decode strict base64, rejecting non-canonical encodings."""
    if not isinstance(data, str) or not data:
        raise AttachmentError(
            "INVALID_IMAGE_BASE64", "image data must be non-empty base64"
        )
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AttachmentError("INVALID_IMAGE_BASE64", "malformed base64") from exc
    if base64.b64encode(raw).decode("ascii") != data:
        raise AttachmentError("INVALID_IMAGE_BASE64", "non-canonical base64")
    return raw


class AttachmentStore(Service):
    """Owns batch limits and ordered commits for encoded images and files."""

    _root: Path | None = None

    def __init__(self, ctx: Any, config: dict[str, Any] | None = None) -> None:
        super().__init__(ctx, "attachments")
        config = config or {}
        self.max_images = int(config.get("maxImages", MAX_IMAGES_PER_BATCH))
        self.max_image_bytes = int(config.get("maxImageBytes", MAX_IMAGE_BYTES))
        self.max_batch_bytes = int(config.get("maxBatchBytes", MAX_BATCH_BYTES))
        raw_root = config.get("root") or config.get("storage_dir")
        self._root: Path | None = (
            Path(str(raw_root)).expanduser().resolve()
            if isinstance(raw_root, (str, Path)) and str(raw_root).strip()
            else None
        )
        self._objects: dict[str, bytes] = {}
        self._refs: dict[str, AttachmentRef] = {}
        self._paths: dict[str, Path] = {}

    @property
    def root(self) -> Path | None:
        """Configured on-disk persistence directory, or ``None`` for in-memory mode."""
        return self._root

    def _blob_path(self, attachment_id: str, media_type: str) -> Path | None:
        if self._root is None:
            return None
        ext = _EXT_BY_MEDIA.get(media_type, ".bin")
        return self._root / f"{attachment_id}{ext}"

    def _meta_path(self, attachment_id: str) -> Path | None:
        if self._root is None:
            return None
        return self._root / f"{attachment_id}.json"

    def _persist_blob(
        self, attachment_id: str, raw: bytes, media_type: str, name: str | None = None
    ) -> Path | None:
        blob_path = self._blob_path(attachment_id, media_type)
        meta_path = self._meta_path(attachment_id)
        if blob_path is None or meta_path is None:
            return None
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_blob = blob_path.with_suffix(blob_path.suffix + ".tmp")
        tmp_blob.write_bytes(raw)
        os.replace(tmp_blob, blob_path)
        meta = {
            "id": attachment_id,
            "mediaType": media_type,
            "size": len(raw),
            "file": blob_path.name,
            **({"name": name} if name else {}),
        }
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
        self._paths[attachment_id] = blob_path
        return blob_path

    def _load_from_disk(self, attachment_id: str) -> tuple[bytes, Path] | None:
        meta_path = self._meta_path(attachment_id)
        if meta_path is None or not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        file_name = meta.get("file")
        if not isinstance(file_name, str) or not file_name:
            return None
        blob_path = meta_path.parent / file_name
        if not blob_path.is_file():
            return None
        raw = blob_path.read_bytes()
        self._objects[attachment_id] = raw
        self._paths[attachment_id] = blob_path
        self._refs[attachment_id] = AttachmentRef(
            attachment_id,
            str(meta.get("mediaType", "application/octet-stream")),
            len(raw),
        )
        return raw, blob_path

    def save_images(self, images: list[dict[str, Any]]) -> list[AttachmentRef]:
        """Validate and commit one ordered batch, returning durable refs."""
        if not isinstance(images, list) or not images:
            raise AttachmentError(
                "INVALID_ARGUMENT", "images must be a non-empty array"
            )
        if len(images) > self.max_images:
            raise AttachmentError(
                "TOO_MANY_IMAGES", "image batch exceeds the count limit"
            )
        decoded: list[tuple[bytes, str, str | None]] = []
        total = 0
        for image in images:
            if not isinstance(image, dict):
                raise AttachmentError(
                    "INVALID_ARGUMENT", "each image must be an object"
                )
            media = image.get("mediaType")
            if media not in MEDIA_TYPES:
                raise AttachmentError(
                    "UNSUPPORTED_MEDIA_TYPE", "unsupported image media type"
                )
            name = image.get("name")
            if name is not None and not isinstance(name, str):
                raise AttachmentError("INVALID_ARGUMENT", "image name must be a string")
            raw = decode_canonical_base64(str(image.get("data", "")))
            if len(raw) > self.max_image_bytes:
                raise AttachmentError(
                    "IMAGE_TOO_LARGE", "image exceeds the per-image limit"
                )
            total += len(raw)
            decoded.append((raw, str(media), name))
        if total > self.max_batch_bytes:
            raise AttachmentError(
                "BATCH_TOO_LARGE", "image batch exceeds the byte limit"
            )
        refs: list[AttachmentRef] = []
        for raw, media, name in decoded:
            digest = hashlib.sha256(raw).hexdigest()
            attachment_id = f"img-{digest[:32]}"
            if attachment_id not in self._objects:
                self._objects[attachment_id] = raw
                self._refs[attachment_id] = AttachmentRef(
                    attachment_id, media, len(raw)
                )
                self._persist_blob(attachment_id, raw, media, name)
            refs.append(self._refs[attachment_id])
        return refs

    def save_file(
        self,
        raw: bytes,
        media_type: str = "application/octet-stream",
        name: str | None = None,
    ) -> AttachmentRef:
        """Commit one binary file attachment and return its durable ref."""
        if not isinstance(raw, bytes) or not raw:
            raise AttachmentError("INVALID_ARGUMENT", "file data must be non-empty")
        if len(raw) > self.max_batch_bytes:
            raise AttachmentError("FILE_TOO_LARGE", "file exceeds the byte limit")
        digest = hashlib.sha256(raw).hexdigest()
        attachment_id = f"file-{digest[:32]}"
        if attachment_id not in self._objects:
            self._objects[attachment_id] = raw
            self._refs[attachment_id] = AttachmentRef(
                attachment_id, media_type, len(raw)
            )
            self._persist_blob(attachment_id, raw, media_type, name)
        return self._refs[attachment_id]

    def admit(self, submitted: list[Any]) -> list[AttachmentRef]:
        """Admit command-submitted encoded image parts."""
        images: list[dict[str, Any]] = []
        for part in submitted:
            if not isinstance(part, dict) or not isinstance(part.get("data"), str):
                raise AttachmentError(
                    "INVALID_ARGUMENT", "submitted part needs encoded data"
                )
            images.append(
                {
                    "data": part["data"],
                    "mediaType": part.get("mediaType"),
                    **({"name": part["name"]} if "name" in part else {}),
                }
            )
        return self.save_images(images)

    def read(self, attachment_id: str) -> bytes:
        """Return committed bytes for one durable reference."""
        raw = self._objects.get(attachment_id)
        if raw is not None:
            return raw
        loaded = self._load_from_disk(attachment_id)
        if loaded is not None:
            return loaded[0]
        raise AttachmentError("NOT_FOUND", f"unknown attachment {attachment_id}")

    def image_host_path(self, attachment_id: str) -> str | None:
        """Return the durable on-disk path for an image attachment, if persisted."""
        if not attachment_id.startswith("img-"):
            return None
        path = self._paths.get(attachment_id)
        if path is not None and path.is_file():
            return str(path)
        loaded = self._load_from_disk(attachment_id)
        return str(loaded[1]) if loaded is not None else None

    def file_host_path(self, attachment_id: str) -> str | None:
        """Return the durable on-disk path for any attachment, if persisted."""
        path = self._paths.get(attachment_id)
        if path is not None and path.is_file():
            return str(path)
        loaded = self._load_from_disk(attachment_id)
        return str(loaded[1]) if loaded is not None else None


def apply(ctx: Any, config: dict[str, Any] | None = None) -> None:
    """Mount the attachment store on the caller's fiber."""
    ctx.provide("attachments", AttachmentStore(ctx, config))
