"""Pure-Python snapshot manifest contracts for M1a (spec §10). No MLX.

The MLX-side ``SequenceSnapshot`` (per-layer array copies) lives in
``brim.backends.mlx_cache``/``mlx_engine``; this module owns the
manifest, its canonical bit-stable serialization, the token digest, and
restore-time verification. Snapshots are same-process, RAM-only objects
in M1a: no disk serializer and no public HTTP snapshot endpoint exists.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Sequence

from brim.engine.cache_types import SnapshotMismatchError

__all__ = [
    "SNAPSHOT_FORMAT_VERSION",
    "SnapshotManifest",
    "canonical_manifest_json",
    "make_manifest",
    "manifest_digest",
    "token_digest",
    "verify_manifest",
]

SNAPSHOT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class SnapshotManifest:
    """Identity of one RAM snapshot (spec §10).

    ``token_digest`` is SHA-256 over the exact token-ID sequence in a
    defined little-endian representation (each token id as a 4-byte
    unsigned little-endian integer, concatenated in logical order).
    Token IDs and digests are never emitted to logs or metrics.
    """

    format_version: int
    model_id: str
    model_revision: str
    layout_digest: str
    token_count: int
    page_size: int
    group_size: int
    token_digest: str


def token_digest(token_ids: Sequence[int]) -> str:
    """SHA-256 over 4-byte little-endian token IDs, in logical order.

    Any change to any token changes the digest (Tier 1 coverage).
    Raises ``ValueError`` on negative ids or ids that do not fit in
    32 bits — vocab sizes never do.
    """
    parts = bytearray()
    for token_id in token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError(
                "token ids must be integers (layout/offset errors surface "
                "as byte counts, never token contents)"
            )
        if token_id < 0 or token_id > 0xFFFFFFFF:
            raise ValueError(f"token id out of u32 range: {token_id}")
        parts += token_id.to_bytes(4, "little")
    return hashlib.sha256(bytes(parts)).hexdigest()


def make_manifest(
    *,
    model_id: str,
    model_revision: str,
    layout_digest: str,
    token_ids: Sequence[int],
    page_size: int,
    group_size: int,
) -> SnapshotManifest:
    """Build a manifest for an exact token sequence (spec §10)."""
    if page_size < 1:
        raise ValueError(f"page_size must be >= 1, got {page_size}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    return SnapshotManifest(
        format_version=SNAPSHOT_FORMAT_VERSION,
        model_id=model_id,
        model_revision=model_revision,
        layout_digest=layout_digest,
        token_count=len(token_ids),
        page_size=page_size,
        group_size=group_size,
        token_digest=token_digest(token_ids),
    )


def canonical_manifest_json(manifest: SnapshotManifest) -> str:
    """Bit-stable canonical JSON of every manifest field."""
    return json.dumps(
        asdict(manifest),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def manifest_digest(manifest: SnapshotManifest) -> str:
    """SHA-256 of the canonical manifest serialization."""
    return hashlib.sha256(
        canonical_manifest_json(manifest).encode("utf-8")
    ).hexdigest()


def verify_manifest(
    manifest: SnapshotManifest,
    *,
    model_id: str,
    model_revision: str,
    layout_digest: str,
    page_size: int,
    group_size: int,
) -> None:
    """Reject a mismatched snapshot BEFORE any live state is touched.

    Raises ``SnapshotMismatchError`` naming the mismatched fields
    (dimensions and counts only — never token IDs or digests).
    """
    mismatches: list[str] = []
    if manifest.format_version != SNAPSHOT_FORMAT_VERSION:
        mismatches.append(
            f"format_version {manifest.format_version} != "
            f"{SNAPSHOT_FORMAT_VERSION}"
        )
    if manifest.model_id != model_id:
        mismatches.append("model_id")
    if manifest.model_revision != model_revision:
        mismatches.append("model_revision")
    if manifest.layout_digest != layout_digest:
        mismatches.append("layout_digest")
    if manifest.page_size != page_size:
        mismatches.append(f"page_size {manifest.page_size} != {page_size}")
    if manifest.group_size != group_size:
        mismatches.append(f"group_size {manifest.group_size} != {group_size}")
    if mismatches:
        raise SnapshotMismatchError(
            "snapshot manifest mismatch: " + ", ".join(mismatches)
        )
