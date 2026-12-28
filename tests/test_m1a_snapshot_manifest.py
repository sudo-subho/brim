"""Tier 1 (spec §10): pure-Python snapshot manifest contracts.

Token digest representation, bit-stable canonical serialization, and
restore-time verification that names mismatched dimensions only — never
token IDs or digests.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from brim.engine.cache_types import SnapshotMismatchError
from brim.engine.snapshot import (
    SNAPSHOT_FORMAT_VERSION,
    SnapshotManifest,
    canonical_manifest_json,
    make_manifest,
    manifest_digest,
    token_digest,
    verify_manifest,
)

MODEL_ID = "Qwen/Qwen3.8-27B-4bit-Test"
REVISION = "0123456789abcdef0123456789abcdef01234567"
LAYOUT_DIGEST = "a" * 64


def make(**overrides) -> SnapshotManifest:
    kwargs = dict(
        model_id=MODEL_ID,
        model_revision=REVISION,
        layout_digest=LAYOUT_DIGEST,
        token_ids=[1, 2, 3, 4],
        page_size=512,
        group_size=64,
    )
    kwargs.update(overrides)
    return make_manifest(**kwargs)


# -- token digest ------------------------------------------------------------


def test_token_digest_is_sha256_of_u32_little_endian():
    # Explicit representation check: each id is 4 bytes little-endian,
    # concatenated in logical order.
    payload = b"".join(t.to_bytes(4, "little") for t in (1, 2, 3))
    assert token_digest([1, 2, 3]) == hashlib.sha256(payload).hexdigest()
    assert token_digest([]) == hashlib.sha256(b"").hexdigest()


def test_token_digest_is_order_sensitive():
    assert token_digest([1, 2, 3]) != token_digest([3, 2, 1])
    assert token_digest([1, 2, 3]) != token_digest([1, 2, 3, 4])
    # A single changed token changes the digest.
    assert token_digest([1, 2, 3]) != token_digest([1, 2, 4])


def test_token_digest_rejects_bad_ids():
    for bad in (-1, 2**32, 2**64, True, "1", 1.5, None):
        with pytest.raises(ValueError):
            token_digest([1, bad])


# -- manifest construction ----------------------------------------------------


def test_make_manifest_fields():
    manifest = make()
    assert manifest.format_version == SNAPSHOT_FORMAT_VERSION == 1
    assert manifest.model_id == MODEL_ID
    assert manifest.model_revision == REVISION
    assert manifest.layout_digest == LAYOUT_DIGEST
    assert manifest.token_count == 4
    assert manifest.page_size == 512
    assert manifest.group_size == 64
    assert manifest.token_digest == token_digest([1, 2, 3, 4])


def test_make_manifest_rejects_bad_dimensions():
    with pytest.raises(ValueError, match="page_size"):
        make(page_size=0)
    with pytest.raises(ValueError, match="group_size"):
        make(group_size=0)


# -- canonical serialization ---------------------------------------------------


def test_canonical_json_is_bit_stable():
    manifest = make()
    first = canonical_manifest_json(manifest)
    second = canonical_manifest_json(manifest)
    assert first == second
    # Deterministic key order and no incidental whitespace.
    assert json.loads(first) == json.loads(
        json.dumps(json.loads(first), sort_keys=True)
    )
    assert ": " not in first and ", " not in first


def test_canonical_json_covers_every_field():
    manifest = make()
    data = json.loads(canonical_manifest_json(manifest))
    assert set(data) == {
        "format_version", "model_id", "model_revision", "layout_digest",
        "token_count", "page_size", "group_size", "token_digest",
    }


def test_manifest_digest_is_sha256_of_canonical_form():
    manifest = make()
    expected = hashlib.sha256(
        canonical_manifest_json(manifest).encode("utf-8")
    ).hexdigest()
    assert manifest_digest(manifest) == expected


def test_manifest_digest_changes_with_identity():
    base = make()
    changed = make(model_revision="f" * 40)
    assert manifest_digest(base) != manifest_digest(changed)
    changed = make(group_size=32)
    assert manifest_digest(base) != manifest_digest(changed)
    changed = make(token_ids=[1, 2, 3, 5])
    assert manifest_digest(base) != manifest_digest(changed)


# -- verification ----------------------------------------------------------------


def test_verify_manifest_accepts_exact_match():
    verify_manifest(
        make(),
        model_id=MODEL_ID,
        model_revision=REVISION,
        layout_digest=LAYOUT_DIGEST,
        page_size=512,
        group_size=64,
    )


def test_verify_manifest_names_each_mismatched_field():
    with pytest.raises(SnapshotMismatchError, match="model_id"):
        verify_manifest(
            make(),
            model_id="other/model",
            model_revision=REVISION,
            layout_digest=LAYOUT_DIGEST,
            page_size=512,
            group_size=64,
        )
    with pytest.raises(SnapshotMismatchError, match="model_revision"):
        verify_manifest(
            make(),
            model_id=MODEL_ID,
            model_revision="f" * 40,
            layout_digest=LAYOUT_DIGEST,
            page_size=512,
            group_size=64,
        )
    with pytest.raises(SnapshotMismatchError, match="layout_digest"):
        verify_manifest(
            make(),
            model_id=MODEL_ID,
            model_revision=REVISION,
            layout_digest="b" * 64,
            page_size=512,
            group_size=64,
        )
    with pytest.raises(SnapshotMismatchError, match="page_size"):
        verify_manifest(
            make(),
            model_id=MODEL_ID,
            model_revision=REVISION,
            layout_digest=LAYOUT_DIGEST,
            page_size=256,
            group_size=64,
        )
    with pytest.raises(SnapshotMismatchError, match="group_size"):
        verify_manifest(
            make(),
            model_id=MODEL_ID,
            model_revision=REVISION,
            layout_digest=LAYOUT_DIGEST,
            page_size=512,
            group_size=32,
        )


def test_verify_manifest_rejects_future_format_version():
    stale = SnapshotManifest(
        format_version=SNAPSHOT_FORMAT_VERSION + 1,
        model_id=MODEL_ID,
        model_revision=REVISION,
        layout_digest=LAYOUT_DIGEST,
        token_count=4,
        page_size=512,
        group_size=64,
        token_digest=token_digest([1, 2, 3, 4]),
    )
    with pytest.raises(SnapshotMismatchError, match="format_version"):
        verify_manifest(
            stale,
            model_id=MODEL_ID,
            model_revision=REVISION,
            layout_digest=LAYOUT_DIGEST,
            page_size=512,
            group_size=64,
        )


def test_verify_manifest_error_leaks_no_token_ids():
    try:
        verify_manifest(
            make(token_ids=[987654, 321]),
            model_id="other/model",
            model_revision=REVISION,
            layout_digest=LAYOUT_DIGEST,
            page_size=512,
            group_size=64,
        )
    except SnapshotMismatchError as exc:
        message = str(exc)
        assert "987654" not in message
        assert "321" not in message
        assert token_digest([987654, 321]) not in message
    else:  # pragma: no cover
        pytest.fail("expected SnapshotMismatchError")
