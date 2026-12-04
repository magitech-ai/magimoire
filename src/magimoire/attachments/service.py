"""Durable in-memory attachment admission for encoded image uploads.

Python-native port of dsh's ``admitEncodedImages`` plus the batch limits from
``AttachmentStore.saveImages``. Encoded uploads are validated and committed
before they enter a session log; only durable references reach the model.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
from dataclasses import dataclass
from typing import Any

from animas import Service

MAX_IMAGES_PER_BATCH = 10
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_BATCH_BYTES = 20 * 1024 * 1024
MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})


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
    """Owns batch limits and ordered commits for encoded images."""

    def __init__(self, ctx: Any, config: dict[str, Any] | None = None) -> None:
        super().__init__(ctx, "attachments")
        config = config or {}
        self.max_images = int(config.get("maxImages", MAX_IMAGES_PER_BATCH))
        self.max_image_bytes = int(config.get("maxImageBytes", MAX_IMAGE_BYTES))
        self.max_batch_bytes = int(config.get("maxBatchBytes", MAX_BATCH_BYTES))
        self._objects: dict[str, bytes] = {}
        self._refs: dict[str, AttachmentRef] = {}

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
        for raw, media, _name in decoded:
            digest = hashlib.sha256(raw).hexdigest()
            attachment_id = f"img-{digest[:32]}"
            if attachment_id not in self._objects:
                self._objects[attachment_id] = raw
                self._refs[attachment_id] = AttachmentRef(
                    attachment_id, media, len(raw)
                )
            refs.append(self._refs[attachment_id])
        return refs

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
        if raw is None:
            raise AttachmentError("NOT_FOUND", f"unknown attachment {attachment_id}")
        return raw


def apply(ctx: Any, config: dict[str, Any] | None = None) -> None:
    """Mount the attachment store on the caller's fiber."""
    ctx.provide("attachments", AttachmentStore(ctx, config))
