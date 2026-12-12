"""Descriptor-safe, bounded storage of opaque encoded artifact bytes."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Never, cast

import pytest

from emend import _artifact_codec as codec
from emend import _artifact_store as store_module
from emend._artifact_store import (
    ArtifactStore,
    ArtifactStoreError,
    ByteIdentity,
    FileIdentity,
    Inventory,
    StoredArtifact,
    TerminalReason,
)

_PAYLOAD = b'{"kind":"opaque","value":[1,2,3]}\n'
_TERMINAL_BYTES = 1024


def make_store(
    root: Path,
    *,
    output_name: str = "output",
    total_limit: int = 1_000_000,
    terminal_bytes: int = _TERMINAL_BYTES,
    max_entries: int = 100,
    roots: tuple[Path, ...] | None = None,
) -> ArtifactStore:
    return ArtifactStore.create(
        owned_roots=(root,) if roots is None else roots,
        output=root / output_name,
        total_limit=total_limit,
        terminal_bytes=terminal_bytes,
        max_entries=max_entries,
    )


def publish(store: ArtifactStore, payload: bytes = _PAYLOAD) -> StoredArtifact:
    return store.publish(
        "report.bin", payload, stored_limit=100_000, decoded_limit=100_000
    )


def terminal_document(path: Path) -> dict[str, object]:
    return cast(dict[str, object], json.loads(path.read_bytes().rstrip(b" ")))


def test_publish_and_read_preserve_opaque_bytes_and_both_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    encoder = codec.encode_artifact
    decoder = codec.decode_artifact
    calls: list[str] = []

    def encode(payload: bytes, *, stored_limit: int, decoded_limit: int) -> bytes:
        calls.append("encode")
        return encoder(payload, stored_limit=stored_limit, decoded_limit=decoded_limit)

    def decode(payload: bytes, *, stored_limit: int, decoded_limit: int) -> bytes:
        calls.append("decode")
        return decoder(payload, stored_limit=stored_limit, decoded_limit=decoded_limit)

    monkeypatch.setattr(codec, "encode_artifact", encode)
    monkeypatch.setattr(codec, "decode_artifact", decode)
    try:
        artifact = publish(store, b"\x00opaque\xff\n")
        encoded = Path(artifact.path).read_bytes()
        assert artifact.encoding == "emend-artifact-v1"
        assert artifact.stored == ByteIdentity(
            len(encoded), hashlib.sha256(encoded).hexdigest()
        )
        assert artifact.decoded == ByteIdentity(
            9, hashlib.sha256(b"\x00opaque\xff\n").hexdigest()
        )
        assert (
            store.read(artifact, stored_limit=len(encoded), decoded_limit=9)
            == b"\x00opaque\xff\n"
        )
        assert calls == ["encode", "decode"]
        assert not list(root.rglob(".emend-stage-*"))
    finally:
        store.close()


def test_inventory_counts_every_distinct_path_and_deduplicates_overlapping_roots(
    tmp_path: Path,
) -> None:
    root = tmp_path / "owned"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (root / "one.bin").write_bytes(b"same")
    (nested / "copy.bin").write_bytes(b"same")
    os.link(root / "one.bin", root / "hard-link.bin")
    store = make_store(root, roots=(root, nested, root))
    try:
        inventory = store.inventory()
        data_files = tuple(
            item
            for item in inventory.files
            if item.path != str(root / "output" / ".emend-terminal.json")
        )
        assert tuple(Path(item.path).name for item in data_files) == (
            "hard-link.bin",
            "copy.bin",
            "one.bin",
        )
        assert inventory.stored_bytes == 3 * len(b"same") + _TERMINAL_BYTES
        assert len({item.path for item in data_files}) == 3
        assert all(
            item.stored.sha256 == hashlib.sha256(b"same").hexdigest()
            for item in data_files
        )
    finally:
        store.close()


def test_inventory_includes_nested_files_and_terminal_allocation(
    tmp_path: Path,
) -> None:
    root = tmp_path / "owned"
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "nested.bin").write_bytes(b"nested")
    store = make_store(root)
    try:
        inventory = store.inventory()
        paths = {item.path for item in inventory.files}
        assert str(root / "a" / "b" / "nested.bin") in paths
        assert str(root / "output" / ".emend-terminal.json") in paths
        assert inventory.stored_bytes == len(b"nested") + _TERMINAL_BYTES
    finally:
        store.close()


@pytest.mark.parametrize("entry", ["symlink", "fifo"])
def test_initial_inventory_rejects_symlinks_and_special_files(
    tmp_path: Path, entry: str
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    if entry == "symlink":
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"outside")
        (root / "escape").symlink_to(outside)
    else:
        os.mkfifo(root / "special")
    with pytest.raises(ArtifactStoreError) as caught:
        make_store(root)
    assert caught.value.reason_code == "inventory_failed"
    assert not (root / "output").exists()


def test_root_path_symlink_is_not_followed(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    real_root.mkdir()
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root, target_is_directory=True)
    with pytest.raises(ArtifactStoreError) as caught:
        ArtifactStore.create(
            owned_roots=(linked_root,),
            output=linked_root / "output",
            total_limit=10_000,
            terminal_bytes=_TERMINAL_BYTES,
            max_entries=10,
        )
    assert caught.value.reason_code == "inventory_failed"
    assert not (real_root / "output").exists()


def test_create_interruption_closes_local_descriptors_and_keeps_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    real_fsync = os.fsync
    calls = 0
    interrupted_fd: int | None = None

    def interrupt_after_terminal_open(descriptor: int) -> None:
        nonlocal calls, interrupted_fd
        calls += 1
        if calls == 2:
            interrupted_fd = descriptor
            raise KeyboardInterrupt
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", interrupt_after_terminal_open)
    with pytest.raises(KeyboardInterrupt):
        make_store(root)
    assert interrupted_fd is not None
    with pytest.raises(OSError):
        os.fstat(interrupted_fd)
    output = root / "output"
    assert output.is_dir()
    assert (output / ".emend-terminal.json").is_file()
    assert (output / ".emend-terminal.json").stat().st_size == _TERMINAL_BYTES


def test_complete_inventory_rejects_unreadable_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()

    def unreadable(*args: object, **kwargs: object) -> Never:
        raise PermissionError("private path detail")

    monkeypatch.setattr(os, "scandir", unreadable)
    with pytest.raises(ArtifactStoreError) as caught:
        make_store(root)
    assert caught.value.reason_code == "inventory_failed"
    assert "private path detail" not in str(caught.value)


def test_inventory_baseexception_latches_writes_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)

    def interrupt(*args: object, **kwargs: object) -> Never:
        raise KeyboardInterrupt

    monkeypatch.setattr(store_module, "_scan", interrupt)
    try:
        with pytest.raises(KeyboardInterrupt):
            store.inventory()
        with pytest.raises(ArtifactStoreError) as caught:
            publish(store)
        assert caught.value.reason_code == "publication_failed"
    finally:
        monkeypatch.undo()
        store.close()


def test_entry_limit_is_checked_before_output_creation(tmp_path: Path) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    with pytest.raises(ArtifactStoreError) as caught:
        make_store(root, max_entries=1)
    assert caught.value.reason_code == "capacity_exceeded"
    assert not (root / "output").exists()
    store = make_store(root, max_entries=2)
    try:
        assert len(store.inventory().files) == 1
    finally:
        store.close()


def test_capacity_admission_charges_staging_and_final_coexistence(
    tmp_path: Path,
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    encoded = codec.encode_artifact(
        _PAYLOAD, stored_limit=100_000, decoded_limit=100_000
    )
    exact_peak = _TERMINAL_BYTES + 2 * len(encoded)
    store = make_store(root, total_limit=exact_peak, max_entries=4)
    try:
        artifact = publish(store)
        assert store.inventory().stored_bytes == _TERMINAL_BYTES + len(encoded)
        assert Path(artifact.path).read_bytes() == encoded
    finally:
        store.close()

    other_root = tmp_path / "other"
    other_root.mkdir()
    store = make_store(other_root, total_limit=exact_peak - 1, max_entries=4)
    try:
        with pytest.raises(ArtifactStoreError) as caught:
            publish(store)
        assert caught.value.reason_code == "capacity_exceeded"
        assert not (other_root / "output" / "report.bin").exists()
        assert not list((other_root / "output").glob(".emend-stage-*"))
    finally:
        store.close()


def test_incompressible_envelope_counts_against_stored_limit(tmp_path: Path) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    payload = hashlib.shake_256(b"artifact-store-expansion").digest(4096)
    encoded = codec.encode_artifact(
        payload, stored_limit=100_000, decoded_limit=len(payload)
    )
    assert len(encoded) > len(payload)
    store = make_store(root)
    try:
        artifact = store.publish(
            "expanded.bin",
            payload,
            stored_limit=len(encoded),
            decoded_limit=len(payload),
        )
        assert artifact.stored.bytes == len(encoded)
        assert (
            store.read(artifact, stored_limit=len(encoded), decoded_limit=len(payload))
            == payload
        )
    finally:
        store.close()


def test_encoding_limits_reject_oversized_input_without_raw_fallback(
    tmp_path: Path,
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    try:
        with pytest.raises(ArtifactStoreError) as caught:
            store.publish("large.bin", b"x" * 20, stored_limit=50, decoded_limit=19)
        assert caught.value.reason_code == "codec_failed"
        assert not (root / "output" / "large.bin").exists()
        with pytest.raises(ArtifactStoreError) as disabled:
            publish(store)
        assert disabled.value.reason_code == "publication_failed"
    finally:
        store.close()


def test_codec_baseexception_latches_writes_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)

    def interrupt(*args: object, **kwargs: object) -> Never:
        raise KeyboardInterrupt

    monkeypatch.setattr(codec, "encode_artifact", interrupt)
    try:
        with pytest.raises(KeyboardInterrupt):
            publish(store)
        with pytest.raises(ArtifactStoreError) as caught:
            publish(store)
        assert caught.value.reason_code == "publication_failed"
    finally:
        monkeypatch.undo()
        store.close()


def test_read_rejects_stored_and_decoded_identity_changes(tmp_path: Path) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    try:
        artifact = publish(store)
        path = Path(artifact.path)
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(ArtifactStoreError) as caught:
            store.read(artifact, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "identity_mismatch"
        path.write_bytes(original)
        altered_decoded = replace(
            artifact,
            decoded=ByteIdentity(
                artifact.decoded.bytes,
                hashlib.sha256(b"different decoded bytes").hexdigest(),
            ),
        )
        with pytest.raises(ArtifactStoreError) as caught:
            store.read(altered_decoded, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "identity_mismatch"
    finally:
        store.close()


def test_read_rejects_malformed_codec_envelope_after_stored_identity_check(
    tmp_path: Path,
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    try:
        artifact = publish(store)
        path = Path(artifact.path)
        corrupted = b"not-an-emend-envelope"
        path.write_bytes(corrupted)
        forged = replace(
            artifact,
            stored=ByteIdentity(len(corrupted), hashlib.sha256(corrupted).hexdigest()),
        )
        with pytest.raises(ArtifactStoreError) as caught:
            store.read(forged, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "codec_failed"
        assert isinstance(caught.value.__cause__, codec.ArtifactCodecError)
    finally:
        store.close()


@pytest.mark.parametrize(
    ("stored_limit", "decoded_limit"),
    [(True, 10), (10, False), (0, 10), (10, -1), ("10", 10)],
)
def test_store_methods_require_positive_builtin_integer_limits(
    tmp_path: Path, stored_limit: object, decoded_limit: object
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    try:
        with pytest.raises(ArtifactStoreError) as caught:
            store.publish(
                "report.bin",
                _PAYLOAD,
                stored_limit=stored_limit,  # type: ignore[arg-type]
                decoded_limit=decoded_limit,  # type: ignore[arg-type]
            )
        assert caught.value.reason_code == "invalid_argument"
    finally:
        store.close()


def test_public_identity_dataclasses_validate_exact_values() -> None:
    digest = hashlib.sha256(b"x").hexdigest()
    with pytest.raises(ValueError):
        ByteIdentity(True, digest)
    with pytest.raises(ValueError):
        ByteIdentity(1, "A" * 64)
    with pytest.raises(ValueError):
        FileIdentity("relative", ByteIdentity(1, digest))
    with pytest.raises(ValueError):
        Inventory((FileIdentity("/root/file", ByteIdentity(1, digest)),), 2)
    with pytest.raises(ValueError):
        StoredArtifact(
            "/root/file", "raw", ByteIdentity(1, digest), ByteIdentity(1, digest)
        )


def test_existing_output_is_not_replaced_and_failure_staging_is_retained(
    tmp_path: Path,
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    (root / "output").mkdir()
    (root / "output" / "prior.bin").write_bytes(b"keep")
    with pytest.raises(ArtifactStoreError) as caught:
        make_store(root)
    assert caught.value.reason_code == "publication_failed"
    assert (root / "output" / "prior.bin").read_bytes() == b"keep"

    fresh_root = tmp_path / "fresh"
    fresh_root.mkdir()
    store = make_store(fresh_root)
    try:
        first = publish(store)
        original = Path(first.path).read_bytes()
        with pytest.raises(ArtifactStoreError) as caught:
            publish(store)
        assert caught.value.reason_code == "publication_failed"
        assert Path(first.path).read_bytes() == original
        assert len(list((fresh_root / "output").glob(".emend-stage-*"))) == 1
    finally:
        store.close()


def test_partial_write_failure_retains_staging_and_disables_normal_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    real_write = os.write
    calls = 0

    def partial_then_fail(descriptor: int, payload: bytes | memoryview) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_write(descriptor, payload[:4])
        raise OSError("secret filesystem detail")

    monkeypatch.setattr(os, "write", partial_then_fail)
    try:
        with pytest.raises(ArtifactStoreError) as caught:
            publish(store)
        assert caught.value.reason_code == "publication_failed"
        assert isinstance(caught.value.__cause__, OSError)
        assert "secret filesystem detail" not in str(caught.value)
        staging = list((root / "output").glob(".emend-stage-*"))
        assert len(staging) == 1 and staging[0].stat().st_size == 4
        with pytest.raises(ArtifactStoreError) as disabled:
            publish(store)
        assert disabled.value.reason_code == "publication_failed"
    finally:
        monkeypatch.undo()
        store.close()


def test_fsync_failure_after_link_keeps_staging_and_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    real_fsync = os.fsync
    calls = 0

    def fail_directory_sync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("private fsync detail")
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fail_directory_sync)
    try:
        with pytest.raises(ArtifactStoreError) as caught:
            publish(store)
        assert caught.value.reason_code == "publication_failed"
        output = root / "output"
        assert (output / "report.bin").is_file()
        assert len(list(output.glob(".emend-stage-*"))) == 1
        assert "private fsync detail" not in str(caught.value)
    finally:
        monkeypatch.undo()
        store.close()


def test_link_failure_retains_complete_staging_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)

    def fail_link(*args: object, **kwargs: object) -> Never:
        raise OSError("link failed")

    monkeypatch.setattr(os, "link", fail_link)
    try:
        with pytest.raises(ArtifactStoreError) as caught:
            publish(store)
        assert caught.value.reason_code == "publication_failed"
        output = root / "output"
        staging = list(output.glob(".emend-stage-*"))
        assert len(staging) == 1
        assert staging[0].stat().st_size > 0
        assert not (output / "report.bin").exists()
    finally:
        monkeypatch.undo()
        store.close()


def test_persistent_inventory_failure_does_not_block_one_shot_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned-नेपाल"
    root.mkdir()
    store = make_store(root)
    scan_calls = 0

    def fail_scan(*args: object, **kwargs: object) -> Never:
        nonlocal scan_calls
        scan_calls += 1
        raise ArtifactStoreError("inventory_failed", "private inventory detail")

    with monkeypatch.context() as patch:
        patch.setattr(store_module, "_scan", fail_scan)
        with pytest.raises(ArtifactStoreError) as caught:
            store.inventory()
        assert caught.value.reason_code == "inventory_failed"

        def forbidden(*args: object, **kwargs: object) -> Never:
            pytest.fail("terminal called a forbidden operation")

        patch.setattr(store_module, "_scan", forbidden)
        patch.setattr(os, "open", forbidden)
        patch.setattr(codec, "encode_artifact", forbidden)
        patch.setattr(codec, "decode_artifact", forbidden)
        receipt = store.terminal(TerminalReason.inventory_failed)
    assert scan_calls == 1
    assert receipt.stored.bytes == _TERMINAL_BYTES
    terminal = terminal_document(Path(receipt.path))
    assert terminal["reason"] == "inventory_failed"
    assert terminal["evidence_complete"] is False
    assert terminal["current_inventory_complete"] is False
    assert terminal["failure_cap_proven"] is False
    store.close()


@pytest.mark.parametrize("reason", list(TerminalReason))
def test_terminal_prebuilt_reason_frames_are_ascii_incomplete_and_one_shot(
    tmp_path: Path, reason: TerminalReason
) -> None:
    root = tmp_path / "owned-नेपाल"
    root.mkdir()
    store = make_store(root)
    try:
        receipt = store.terminal(reason)
        raw = Path(receipt.path).read_bytes()
        assert len(raw) == _TERMINAL_BYTES
        assert raw.isascii()
        document = json.loads(raw.rstrip(b" "))
        assert document["reason"] == reason.value
        assert document["accounting"] == "baseline-observations"
        assert document["evidence_complete"] is False
        assert document["current_inventory_complete"] is False
        assert document["failure_cap_proven"] is False
        assert receipt.stored == ByteIdentity(len(raw), hashlib.sha256(raw).hexdigest())
        with pytest.raises(ArtifactStoreError) as caught:
            store.terminal(reason)
        assert caught.value.reason_code == "terminal_exhausted"
    finally:
        store.close()


def test_terminal_fails_once_without_a_second_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    calls = 0

    def fail_write(*args: object, **kwargs: object) -> Never:
        nonlocal calls
        calls += 1
        raise OSError("private terminal detail")

    monkeypatch.setattr(os, "pwrite", fail_write)
    try:
        with pytest.raises(ArtifactStoreError) as caught:
            store.terminal(TerminalReason.publication_failed)
        assert caught.value.reason_code == "terminal_failed"
        assert isinstance(caught.value.__cause__, OSError)
        with pytest.raises(ArtifactStoreError) as exhausted:
            store.terminal(TerminalReason.interrupted)
        assert exhausted.value.reason_code == "terminal_exhausted"
        assert calls == 1
    finally:
        monkeypatch.undo()
        store.close()


def test_terminal_reservation_must_fit_all_frames_before_output_creation(
    tmp_path: Path,
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    with pytest.raises(ArtifactStoreError) as caught:
        make_store(root, terminal_bytes=8)
    assert caught.value.reason_code == "capacity_exceeded"
    assert not (root / "output").exists()


def test_capacity_failure_terminal_needs_no_admission_or_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    encoded = codec.encode_artifact(
        _PAYLOAD, stored_limit=100_000, decoded_limit=100_000
    )
    store = make_store(
        root, total_limit=_TERMINAL_BYTES + 2 * len(encoded) - 1, max_entries=4
    )
    try:
        with pytest.raises(ArtifactStoreError) as caught:
            publish(store)
        assert caught.value.reason_code == "capacity_exceeded"

        def forbidden(*args: object, **kwargs: object) -> Never:
            pytest.fail("terminal tried to rescan, reopen, or re-encode")

        monkeypatch.setattr(store_module, "_scan", forbidden)
        monkeypatch.setattr(os, "open", forbidden)
        monkeypatch.setattr(codec, "encode_artifact", forbidden)
        monkeypatch.setattr(codec, "decode_artifact", forbidden)
        receipt = store.terminal(TerminalReason.capacity_exceeded)
        assert terminal_document(Path(receipt.path))["reason"] == "capacity_exceeded"
    finally:
        monkeypatch.undo()
        store.close()


def test_close_is_idempotent_and_deletes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    artifact = publish(store)
    terminal_path = root / "output" / ".emend-terminal.json"
    artifact_path = Path(artifact.path)
    artifact_bytes = artifact_path.read_bytes()
    store.close()
    store.close()
    assert artifact_path.read_bytes() == artifact_bytes
    assert terminal_path.is_file()
    with pytest.raises(ArtifactStoreError) as caught:
        store.inventory()
    assert caught.value.reason_code == "closed"


def test_close_attempts_every_descriptor_and_preserves_failure_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    expected = [
        store._terminal_fd,
        store._output_fd,
        *(item.descriptor for item in reversed(store._roots)),
    ]
    real_close = os.close
    calls: list[int] = []

    def close_then_fail(descriptor: int) -> None:
        calls.append(descriptor)
        real_close(descriptor)
        if descriptor in (expected[0], expected[-1]):
            raise OSError("close failure")

    monkeypatch.setattr(os, "close", close_then_fail)
    with pytest.raises(ArtifactStoreError) as caught:
        store.close()
    assert caught.value.reason_code == "close_failed"
    assert calls == expected
    cause = caught.value.__cause__
    assert isinstance(cause, BaseExceptionGroup)
    assert len(cause.exceptions) == 2
    store.close()
