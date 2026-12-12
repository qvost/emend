"""Descriptor-safe, bounded storage of opaque encoded artifact bytes."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
from collections.abc import Callable, Iterator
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
    read_stored_artifact,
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


@pytest.fixture
def persisted_store(tmp_path: Path) -> Iterator[tuple[ArtifactStore, StoredArtifact]]:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    try:
        yield store, publish(store)
    finally:
        store.close()


@pytest.fixture(params=["module", "instance"])
def persisted_reader(
    request: pytest.FixtureRequest,
    persisted_store: tuple[ArtifactStore, StoredArtifact],
) -> Callable[..., bytes]:
    store, _ = persisted_store
    return read_stored_artifact if request.param == "module" else store.read


def persisted_forbidden(*args: object, **kwargs: object) -> Never:
    pytest.fail("persisted reader reached a forbidden operation")


def persisted_snapshot(root: Path) -> tuple[tuple[str, int | None, str | None], ...]:
    return tuple(
        (
            str(path.relative_to(root)),
            path.stat().st_size if path.is_file() else None,
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
        )
        for path in sorted(root.rglob("*"))
    )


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


@pytest.mark.parametrize("payload", [b"", bytes(range(256)), b'{ "z": 1, "a": 2 }\n'])
def test_persisted_read_returns_exact_bytes_after_publisher_close(
    tmp_path: Path, payload: bytes
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    try:
        artifact = publish(store, payload)
    finally:
        store.close()
    assert (
        read_stored_artifact(
            artifact,
            stored_limit=artifact.stored.bytes,
            decoded_limit=max(1, artifact.decoded.bytes),
        )
        == payload
    )


def test_persisted_instance_closed_rejection_precedes_new_metadata_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    artifact = publish(store)
    store.close()

    def forbidden(*args: object, **kwargs: object) -> Never:
        pytest.fail("closed reader reached file I/O or codec")

    monkeypatch.setattr(os, "open", forbidden)
    monkeypatch.setattr(codec, "decode_artifact", forbidden)
    for stored_limit, decoded_limit in ((False, 0), (1, 1)):
        with pytest.raises(
            ArtifactStoreError, match="artifact store is closed"
        ) as caught:
            store.read(artifact, stored_limit=stored_limit, decoded_limit=decoded_limit)
        assert caught.value.reason_code == "closed"


def test_persisted_instance_foreign_output_rejection_precedes_receipt_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    try:
        artifact = replace(
            publish(store), path=str(tmp_path / "foreign" / "report.bin")
        )

        def forbidden(*args: object, **kwargs: object) -> Never:
            pytest.fail("foreign output reader reached file I/O or codec")

        with monkeypatch.context() as patch:
            patch.setattr(os, "open", forbidden)
            patch.setattr(codec, "decode_artifact", forbidden)
            with pytest.raises(
                ArtifactStoreError, match="outside this output"
            ) as caught:
                store.read(artifact, stored_limit=1, decoded_limit=1)
            assert caught.value.reason_code == "invalid_argument"
    finally:
        store.close()


@pytest.mark.parametrize(
    "payload", [b"", bytes(range(256)), b'{ "z": 1,\r\n"a": 2 }\n']
)
def test_persisted_reconstructed_receipt_performs_no_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    root = tmp_path / "owned"
    root.mkdir()
    store = make_store(root)
    try:
        artifact = publish(store, payload)
        path, encoding = artifact.path, artifact.encoding
        stored_bytes, stored_hash = artifact.stored.bytes, artifact.stored.sha256
        decoded_bytes, decoded_hash = artifact.decoded.bytes, artifact.decoded.sha256
    finally:
        store.close()
    del artifact, store
    receipt = StoredArtifact(
        path,
        encoding,
        ByteIdentity(stored_bytes, stored_hash),
        ByteIdentity(decoded_bytes, decoded_hash),
    )
    before = persisted_snapshot(root)
    real_open = os.open
    opened: list[tuple[str, int, int | None]] = []

    def readonly_open(
        path: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        assert flags & os.O_ACCMODE == os.O_RDONLY
        assert not flags & (os.O_CREAT | os.O_EXCL | os.O_TRUNC | os.O_APPEND)
        assert flags & os.O_TMPFILE != os.O_TMPFILE
        assert flags & os.O_NOFOLLOW
        opened.append((path, flags, dir_fd))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(ArtifactStore, "create", persisted_forbidden)
        patch.setattr(ArtifactStore, "inventory", persisted_forbidden)
        patch.setattr(ArtifactStore, "publish", persisted_forbidden)
        patch.setattr(ArtifactStore, "terminal", persisted_forbidden)
        patch.setattr(store_module, "_scan", persisted_forbidden)
        patch.setattr(store_module, "_open_directory", persisted_forbidden)
        patch.setattr(codec, "encode_artifact", persisted_forbidden)
        patch.setattr("builtins.open", persisted_forbidden)
        patch.setattr("io.open", persisted_forbidden)
        for name in (
            "mkdir",
            "makedirs",
            "write",
            "pwrite",
            "writev",
            "pwritev",
            "posix_fallocate",
            "ftruncate",
            "truncate",
            "link",
            "unlink",
            "remove",
            "rename",
            "replace",
            "rmdir",
            "fsync",
            "fdatasync",
        ):
            patch.setattr(os, name, persisted_forbidden)
        patch.setattr(os, "open", readonly_open)
        assert (
            read_stored_artifact(
                receipt, stored_limit=stored_bytes, decoded_limit=max(1, decoded_bytes)
            )
            == payload
        )
    assert opened[0][0] == os.sep and opened[0][2] is None
    assert [item[0] for item in opened] == [*Path(path).parent.parts, Path(path).name]
    assert all(flags & os.O_DIRECTORY for _, flags, _ in opened[:-1])
    assert opened[-1][1] & os.O_NONBLOCK
    assert persisted_snapshot(root) == before


@pytest.mark.parametrize("limit_name", ["stored_limit", "decoded_limit"])
@pytest.mark.parametrize("bad_limit", [True, False, 0, -1, 1.5, "100", None])
def test_persisted_limits_reject_invalid_values_before_io(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    limit_name: str,
    bad_limit: object,
) -> None:
    _, artifact = persisted_store
    limits = {"stored_limit": 100_000, "decoded_limit": 100_000}
    limits[limit_name] = cast(int, bad_limit)
    with monkeypatch.context() as patch:
        patch.setattr(os, "open", persisted_forbidden)
        patch.setattr(codec, "decode_artifact", persisted_forbidden)
        with pytest.raises(
            ArtifactStoreError, match=f"{limit_name} must be a positive integer"
        ) as caught:
            persisted_reader(artifact, **limits)
        assert caught.value.reason_code == "invalid_argument"


@pytest.mark.parametrize("identity_name", ["stored", "decoded"])
def test_persisted_declared_lengths_reject_overflow_before_io(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    identity_name: str,
) -> None:
    _, artifact = persisted_store
    limits = {"stored_limit": 100_000, "decoded_limit": 100_000}
    identity = artifact.stored if identity_name == "stored" else artifact.decoded
    limits[f"{identity_name}_limit"] = identity.bytes - 1
    with monkeypatch.context() as patch:
        patch.setattr(os, "open", persisted_forbidden)
        patch.setattr(codec, "decode_artifact", persisted_forbidden)
        with pytest.raises(
            ArtifactStoreError, match=f"{identity_name} receipt exceeds"
        ) as caught:
            persisted_reader(artifact, **limits)
        assert caught.value.reason_code == "invalid_argument"


@pytest.mark.parametrize("bad_receipt", ["object", "subclass", "encoding"])
def test_persisted_requires_exact_receipt_and_encoding(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    bad_receipt: str,
) -> None:
    _, artifact = persisted_store

    class ReceiptSubclass(StoredArtifact):
        pass

    receipt: object = object()
    if bad_receipt == "subclass":
        receipt = ReceiptSubclass(
            artifact.path, artifact.encoding, artifact.stored, artifact.decoded
        )
    elif bad_receipt == "encoding":
        receipt = replace(artifact)
        object.__setattr__(receipt, "encoding", "raw")
    with monkeypatch.context() as patch:
        patch.setattr(os, "open", persisted_forbidden)
        patch.setattr(codec, "decode_artifact", persisted_forbidden)
        with pytest.raises(ArtifactStoreError) as caught:
            persisted_reader(receipt, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "invalid_argument"


@pytest.mark.parametrize(
    "name", [".emend-terminal.json", ".emend-stage-x", "a b", "é", "x" * 129]
)
def test_persisted_validates_basename_before_declared_lengths(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    _, artifact = persisted_store
    artifact = replace(artifact, path=str(Path(artifact.path).with_name(name)))
    with monkeypatch.context() as patch:
        patch.setattr(os, "open", persisted_forbidden)
        patch.setattr(codec, "decode_artifact", persisted_forbidden)
        with pytest.raises(ArtifactStoreError, match="artifact name must be") as caught:
            persisted_reader(artifact, stored_limit=1, decoded_limit=1)
        assert caught.value.reason_code == "invalid_argument"


@pytest.mark.parametrize("capability", ["O_NOFOLLOW", "O_NONBLOCK"])
def test_persisted_rejects_missing_safe_leaf_capability_before_io(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    capability: str,
) -> None:
    _, artifact = persisted_store
    with monkeypatch.context() as patch:
        patch.delattr(os, capability)
        patch.setattr(os, "open", persisted_forbidden)
        with pytest.raises(ArtifactStoreError, match="unavailable") as caught:
            persisted_reader(artifact, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "invalid_argument"


def test_persisted_rejects_missing_safe_directory_capability_before_io(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, artifact = persisted_store
    with monkeypatch.context() as patch:
        patch.delattr(os, "O_DIRECTORY")
        patch.setattr(os, "open", persisted_forbidden)
        with pytest.raises(
            ArtifactStoreError, match="safe directory descriptors are unavailable"
        ) as caught:
            read_stored_artifact(artifact, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "invalid_argument"


@pytest.mark.parametrize("identity_name", ["stored", "decoded"])
@pytest.mark.parametrize("field", ["length", "hash"])
def test_persisted_checks_both_receipt_lengths_and_hashes(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    identity_name: str,
    field: str,
) -> None:
    _, artifact = persisted_store
    identity = artifact.stored if identity_name == "stored" else artifact.decoded
    altered = ByteIdentity(
        identity.bytes + (field == "length"),
        "0" * 64 if field == "hash" else identity.sha256,
    )
    artifact = (
        replace(artifact, stored=altered)
        if identity_name == "stored"
        else replace(artifact, decoded=altered)
    )
    with monkeypatch.context() as patch:
        if identity_name == "stored":
            patch.setattr(codec, "decode_artifact", persisted_forbidden)
            if field == "length":
                patch.setattr(os, "read", persisted_forbidden)
        with pytest.raises(
            ArtifactStoreError, match=f"{identity_name} artifact identity differs"
        ) as caught:
            persisted_reader(artifact, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "identity_mismatch"


@pytest.mark.parametrize(
    "stream",
    ["malformed", "truncated-header", "truncated-stream", "trailing", "expansion"],
)
def test_persisted_uses_actual_codec_after_matching_stored_identity(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    stream: str,
) -> None:
    _, artifact = persisted_store
    path = Path(artifact.path)
    original = path.read_bytes()
    decoded_limit = 100_000
    if stream == "malformed":
        encoded = original[:49] + b"not a zlib stream"
    elif stream == "truncated-header":
        encoded = original[:48]
    elif stream == "truncated-stream":
        encoded = original[:-1]
    elif stream == "trailing":
        encoded = original + b"\0"
    else:
        payload = b"x" * 200_000
        encoded = codec.encode_artifact(
            payload, stored_limit=100_000, decoded_limit=len(payload)
        )
        decoded_limit = 100
        artifact = replace(
            artifact, decoded=ByteIdentity(1, hashlib.sha256(b"x").hexdigest())
        )
    path.write_bytes(encoded)
    artifact = replace(
        artifact, stored=ByteIdentity(len(encoded), hashlib.sha256(encoded).hexdigest())
    )
    with pytest.raises(ArtifactStoreError, match="artifact decoding failed") as caught:
        persisted_reader(
            artifact, stored_limit=len(encoded), decoded_limit=decoded_limit
        )
    assert caught.value.reason_code == "codec_failed"
    assert isinstance(caught.value.__cause__, codec.ArtifactCodecError)


@pytest.mark.parametrize("leaf", ["missing", "symlink", "directory", "fifo"])
def test_persisted_rejects_hostile_leaf_without_blocking(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    leaf: str,
) -> None:
    _, artifact = persisted_store
    path = Path(artifact.path)
    target = path.with_name("target.bin")
    path.rename(target)
    if leaf == "symlink":
        path.symlink_to(target)
    elif leaf == "directory":
        path.mkdir()
    elif leaf == "fifo":
        os.mkfifo(path)
    real_open = os.open
    opened_leaf = False

    def check_leaf_flags(
        name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        nonlocal opened_leaf
        if name == path.name:
            assert flags & os.O_NONBLOCK
            assert flags & os.O_NOFOLLOW
            assert flags & os.O_ACCMODE == os.O_RDONLY
            assert dir_fd is not None
            opened_leaf = True
        return real_open(name, flags, mode, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", check_leaf_flags)
        patch.setattr(os, "read", persisted_forbidden)
        patch.setattr(codec, "decode_artifact", persisted_forbidden)
        with pytest.raises(ArtifactStoreError) as caught:
            persisted_reader(artifact, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "read_failed"
    assert opened_leaf
    if leaf in ("missing", "symlink"):
        assert isinstance(caught.value.__cause__, OSError)
    else:
        assert str(caught.value) == "stored artifact is not a bounded regular file"


def test_persisted_rejects_intermediate_symlink(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, artifact = persisted_store
    output = Path(artifact.path).parent
    moved = output.with_name("moved")
    output.rename(moved)
    output.symlink_to(moved, target_is_directory=True)
    with monkeypatch.context() as patch:
        patch.setattr(os, "read", persisted_forbidden)
        with pytest.raises(ArtifactStoreError) as caught:
            read_stored_artifact(artifact, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value.reason_code == "read_failed"
        assert isinstance(caught.value.__cause__, OSError)
    assert store.read(artifact, stored_limit=100_000, decoded_limit=100_000) == _PAYLOAD


def test_persisted_initial_file_bound_precedes_receipt_mismatch(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, artifact = persisted_store
    with Path(artifact.path).open("ab") as output:
        output.write(b"growth")
    with monkeypatch.context() as patch:
        patch.setattr(os, "read", persisted_forbidden)
        patch.setattr(codec, "decode_artifact", persisted_forbidden)
        with pytest.raises(ArtifactStoreError) as caught:
            persisted_reader(
                artifact, stored_limit=artifact.stored.bytes, decoded_limit=100_000
            )
        assert caught.value.reason_code == "read_failed"


@pytest.mark.parametrize("short_reads", [False, True])
@pytest.mark.parametrize("exact_limits", [False, True])
def test_persisted_read_requests_are_bounded_and_accept_short_reads(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    short_reads: bool,
    exact_limits: bool,
) -> None:
    store, _ = persisted_store
    payload = hashlib.shake_256(b"persisted-multiple-chunks").digest(160_000)
    artifact = store.publish(
        "large.bin", payload, stored_limit=170_000, decoded_limit=len(payload)
    )
    real_read = os.read
    total = 0
    requests: list[int] = []
    decoder = codec.decode_artifact
    decoded_calls: list[tuple[int, int]] = []
    stored_limit = artifact.stored.bytes + (0 if exact_limits else 123)
    decoded_limit = len(payload) + (0 if exact_limits else 456)

    def bounded_read(descriptor: int, count: int) -> bytes:
        nonlocal total
        assert 0 < count <= min(65_536, stored_limit + 1 - total)
        requests.append(count)
        block = real_read(descriptor, min(count, 997) if short_reads else count)
        total += len(block)
        return block

    def decode(encoded: bytes, *, stored_limit: int, decoded_limit: int) -> bytes:
        decoded_calls.append((stored_limit, decoded_limit))
        return decoder(encoded, stored_limit=stored_limit, decoded_limit=decoded_limit)

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", bounded_read)
        patch.setattr(codec, "decode_artifact", decode)
        assert (
            persisted_reader(
                artifact, stored_limit=stored_limit, decoded_limit=decoded_limit
            )
            == payload
        )
    assert total == artifact.stored.bytes
    assert len(requests) > 3
    assert decoded_calls == [(stored_limit, decoded_limit)]


@pytest.mark.parametrize(
    "change", ["growth", "overflow", "truncation", "growth-at-eof", "truncation-at-eof"]
)
def test_persisted_rejects_size_changes_during_read(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    _, artifact = persisted_store
    path = Path(artifact.path)
    original = path.read_bytes()
    real_read = os.read
    requests: list[int] = []
    total = 0
    changed = False
    stored_limit = artifact.stored.bytes if change == "overflow" else 100_000

    def change_during_read(descriptor: int, count: int) -> bytes:
        nonlocal total, changed
        assert 0 < count <= min(65_536, stored_limit + 1 - total)
        requests.append(count)
        if not changed and not change.endswith("at-eof"):
            path.write_bytes(
                original[:-1] if change == "truncation" else original + b"growth"
            )
            changed = True
        block = real_read(descriptor, count)
        if not block and not changed:
            path.write_bytes(
                original[:-1] if change == "truncation-at-eof" else original + b"growth"
            )
            changed = True
        total += len(block)
        return block

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", change_during_read)
        patch.setattr(codec, "decode_artifact", persisted_forbidden)
        with pytest.raises(ArtifactStoreError) as caught:
            persisted_reader(artifact, stored_limit=stored_limit, decoded_limit=100_000)
        assert caught.value.reason_code == "read_failed"
    assert changed and requests
    assert total <= stored_limit + 1


@pytest.mark.parametrize("phase", ["open", "fstat", "read", "decode"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_persisted_faults_close_owned_descriptors_and_preserve_borrowed_parent(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    interrupted: bool,
) -> None:
    store, artifact = persisted_store
    primary = (
        KeyboardInterrupt() if interrupted else OSError("private operation detail")
    )
    real_open = os.open
    real_close = os.close
    acquired: list[int] = []
    closed: list[int] = []
    state = (
        store._reserved_bytes,
        store._reserved_entries,
        store._stage_counter,
        store._failed,
        store._terminal_used,
    )

    def track_open(
        name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if phase == "open" and name == Path(artifact.path).name:
            raise primary
        descriptor = real_open(name, flags, mode, dir_fd=dir_fd)
        acquired.append(descriptor)
        return descriptor

    def track_close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)

    def fail(*args: object, **kwargs: object) -> Never:
        raise primary

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", track_open)
        patch.setattr(os, "close", track_close)
        if phase in ("fstat", "read"):
            patch.setattr(os, phase, fail)
        elif phase == "decode":
            patch.setattr(codec, "decode_artifact", fail)
        if interrupted:
            with pytest.raises(KeyboardInterrupt) as interruption:
                persisted_reader(artifact, stored_limit=100_000, decoded_limit=100_000)
            assert interruption.value is primary
        else:
            with pytest.raises(ArtifactStoreError) as caught:
                persisted_reader(artifact, stored_limit=100_000, decoded_limit=100_000)
            assert caught.value.reason_code == (
                "codec_failed" if phase == "decode" else "read_failed"
            )
            assert caught.value.__cause__ is primary
            assert str(caught.value) == (
                "artifact decoding failed"
                if phase == "decode"
                else "stored artifact read failed"
            )
    assert closed == list(reversed(acquired))
    assert store._output_fd not in closed
    assert stat.S_ISDIR(os.fstat(store._output_fd).st_mode)
    for descriptor in acquired:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    assert state == (
        store._reserved_bytes,
        store._reserved_entries,
        store._stage_counter,
        store._failed,
        store._terminal_used,
    )
    assert store.read(artifact, stored_limit=100_000, decoded_limit=100_000) == _PAYLOAD
    assert store.inventory().stored_bytes == _TERMINAL_BYTES + artifact.stored.bytes
    store.publish(
        "after-read.bin", b"still writable", stored_limit=100_000, decoded_limit=100_000
    )
    assert Path(store.terminal(TerminalReason.interrupted).path).is_file()


@pytest.mark.parametrize("fail_depth", [1, 3, -1])
@pytest.mark.parametrize("close_faults", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
def test_persisted_partial_parent_traversal_retains_every_acquisition_and_fault(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    monkeypatch: pytest.MonkeyPatch,
    fail_depth: int,
    close_faults: bool,
    interrupted: bool,
) -> None:
    _, artifact = persisted_store
    parts = Path(artifact.path).parent.parts
    depth = len(parts) - 1 if fail_depth == -1 else fail_depth
    primary = (
        KeyboardInterrupt() if interrupted else OSError("private traversal detail")
    )
    first_close = OSError("later acquired descriptor close")
    last_close = OSError("earlier acquired descriptor close")
    real_open = os.open
    real_close = os.close
    acquired: list[int] = []
    closed: list[int] = []
    open_calls: list[tuple[str, int | None]] = []

    def partial_open(
        name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        assert not closed
        open_calls.append((name, dir_fd))
        assert name == parts[len(acquired)]
        assert dir_fd == (acquired[-1] if acquired else None)
        assert flags & os.O_DIRECTORY and flags & os.O_NOFOLLOW
        assert flags & os.O_ACCMODE == os.O_RDONLY
        if len(acquired) == depth:
            raise primary
        descriptor = real_open(name, flags, mode, dir_fd=dir_fd)
        acquired.append(descriptor)
        return descriptor

    def close_then_fail(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)
        if close_faults and descriptor == acquired[-1]:
            raise first_close
        if close_faults and descriptor == acquired[0]:
            raise last_close

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", partial_open)
        patch.setattr(os, "close", close_then_fail)
        if interrupted and close_faults:
            with pytest.raises(BaseExceptionGroup) as group:
                read_stored_artifact(
                    artifact, stored_limit=100_000, decoded_limit=100_000
                )
            cause: BaseException | None = group.value
        elif interrupted:
            with pytest.raises(KeyboardInterrupt) as interruption:
                read_stored_artifact(
                    artifact, stored_limit=100_000, decoded_limit=100_000
                )
            assert interruption.value is primary
            cause = primary
        else:
            with pytest.raises(
                ArtifactStoreError, match="stored artifact read failed"
            ) as caught:
                read_stored_artifact(
                    artifact, stored_limit=100_000, decoded_limit=100_000
                )
            assert caught.value.reason_code == "read_failed"
            cause = caught.value.__cause__
    assert len(open_calls) == depth + 1
    assert len(acquired) == depth
    assert closed == list(reversed(acquired))
    if close_faults:
        assert isinstance(cause, BaseExceptionGroup)
        expected = (
            (primary, first_close) if depth == 1 else (primary, first_close, last_close)
        )
        assert cause.exceptions == expected
    else:
        assert cause is primary
    for descriptor in acquired:
        with pytest.raises(OSError):
            os.fstat(descriptor)


class PersistedUnprintableError(OSError):
    def __str__(self) -> str:
        raise AssertionError("exception text must not be rendered")


@pytest.mark.parametrize(
    "failure",
    [
        "success",
        "read",
        "decode",
        "store",
        "decode-store",
        "interrupt",
        "close-interrupt",
    ],
)
def test_persisted_cleanup_groups_keep_primary_and_every_close_fault_in_order(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    store, artifact = persisted_store
    if failure == "interrupt":
        primary: BaseException = KeyboardInterrupt()
    elif failure in ("store", "decode-store"):
        primary = ArtifactStoreError(
            "identity_mismatch", "stored artifact identity differs"
        )
    else:
        primary = PersistedUnprintableError()
    real_open = os.open
    real_close = os.close
    acquired: list[int] = []
    closed: list[int] = []
    close_failures: list[BaseException] = []

    def track_open(
        name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        descriptor = real_open(name, flags, mode, dir_fd=dir_fd)
        acquired.append(descriptor)
        return descriptor

    def close_then_fail(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)
        if descriptor in (acquired[-1], acquired[0]):
            error = (
                KeyboardInterrupt()
                if failure == "close-interrupt"
                else PersistedUnprintableError()
            )
            close_failures.append(error)
            raise error

    def fail(*args: object, **kwargs: object) -> Never:
        raise primary

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", track_open)
        patch.setattr(os, "close", close_then_fail)
        if failure in ("read", "store", "interrupt"):
            patch.setattr(os, "read", fail)
        elif failure in ("decode", "decode-store"):
            patch.setattr(codec, "decode_artifact", fail)
        if failure == "interrupt":
            with pytest.raises(BaseExceptionGroup) as interrupted:
                persisted_reader(artifact, stored_limit=100_000, decoded_limit=100_000)
            assert interrupted.value.exceptions == (primary, *close_failures)
        else:
            with pytest.raises(ArtifactStoreError) as caught:
                persisted_reader(artifact, stored_limit=100_000, decoded_limit=100_000)
            if failure in ("success", "close-interrupt"):
                assert caught.value.reason_code == "close_failed"
                assert str(caught.value) == "one or more descriptors failed to close"
                expected = tuple(close_failures)
            else:
                assert caught.value.reason_code == (
                    "identity_mismatch"
                    if failure == "store"
                    else "codec_failed"
                    if failure in ("decode", "decode-store")
                    else "read_failed"
                )
                assert str(caught.value) == (
                    "stored artifact identity differs"
                    if failure == "store"
                    else "artifact decoding failed"
                    if failure in ("decode", "decode-store")
                    else "stored artifact read failed"
                )
                expected = (primary, *close_failures)
            cause = caught.value.__cause__
            assert isinstance(cause, BaseExceptionGroup)
            assert cause.exceptions == expected
    assert closed == list(reversed(acquired))
    assert len(close_failures) == (1 if len(acquired) == 1 else 2)
    assert store._output_fd not in closed
    assert stat.S_ISDIR(os.fstat(store._output_fd).st_mode)
    for descriptor in acquired:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    assert store.read(artifact, stored_limit=100_000, decoded_limit=100_000) == _PAYLOAD


def test_persisted_ordinary_store_failure_is_unchanged_when_closes_succeed(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    persisted_reader: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, artifact = persisted_store
    primary = ArtifactStoreError("read_failed", "stored artifact read failed")

    def fail(*args: object, **kwargs: object) -> Never:
        raise primary

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", fail)
        with pytest.raises(ArtifactStoreError) as caught:
            persisted_reader(artifact, stored_limit=100_000, decoded_limit=100_000)
        assert caught.value is primary


def test_persisted_instance_holds_lock_and_parent_through_rename_and_cleanup(
    persisted_store: tuple[ArtifactStore, StoredArtifact],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, artifact = persisted_store
    output = Path(artifact.path).parent
    output.rename(output.with_name("moved"))
    real_open, real_read, real_close = os.open, os.read, os.close
    decoder = codec.decode_artifact
    opened: list[int] = []
    closed: list[int] = []
    phases: list[str] = []

    def require_lock(phase: str) -> None:
        acquired: list[bool] = []

        def try_lock() -> None:
            held = store._lock.acquire(blocking=False)
            acquired.append(held)
            if held:
                store._lock.release()

        thread = threading.Thread(target=try_lock)
        thread.start()
        thread.join(timeout=1)
        assert not thread.is_alive()
        assert acquired == [False]
        phases.append(phase)

    def open_leaf(
        name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        require_lock("open")
        assert name == Path(artifact.path).name
        assert dir_fd == store._output_fd
        assert flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW
        descriptor = real_open(name, flags, mode, dir_fd=dir_fd)
        opened.append(descriptor)
        return descriptor

    def read_leaf(descriptor: int, count: int) -> bytes:
        require_lock("read")
        assert descriptor == opened[-1]
        return real_read(descriptor, count)

    def decode(encoded: bytes, *, stored_limit: int, decoded_limit: int) -> bytes:
        require_lock("decode")
        return decoder(encoded, stored_limit=stored_limit, decoded_limit=decoded_limit)

    def close_leaf(descriptor: int) -> None:
        require_lock("close")
        assert descriptor == opened[-1]
        closed.append(descriptor)
        real_close(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(store_module, "read_stored_artifact", persisted_forbidden)
        patch.setattr(store_module, "_open_read_directory", persisted_forbidden)
        patch.setattr(store_module, "_open_directory", persisted_forbidden)
        patch.setattr(os, "open", open_leaf)
        patch.setattr(os, "read", read_leaf)
        patch.setattr(codec, "decode_artifact", decode)
        patch.setattr(os, "close", close_leaf)
        assert (
            store.read(artifact, stored_limit=100_000, decoded_limit=100_000)
            == _PAYLOAD
        )
    assert len(opened) == 1 and closed == opened
    assert phases == ["open", "read", "read", "decode", "close"]
    assert stat.S_ISDIR(os.fstat(store._output_fd).st_mode)


def ordered_leaves(error: BaseException) -> tuple[BaseException, ...]:
    if isinstance(error, BaseExceptionGroup):
        return tuple(
            leaf for child in error.exceptions for leaf in ordered_leaves(child)
        )
    if isinstance(error.__cause__, BaseExceptionGroup):
        return ordered_leaves(error.__cause__)
    return (error,)


def test_local_output_owns_only_its_subtree_and_raw_transport(tmp_path: Path) -> None:
    (tmp_path / "sibling").mkdir()
    (tmp_path / "sibling" / "too-large").write_bytes(b"x" * 20_000)
    os.mkfifo(tmp_path / "prerequisite-fifo")
    store = ArtifactStore.create_output(
        output=tmp_path / "child", total_limit=1044, terminal_bytes=1024, max_entries=3
    )
    try:
        assert store._roots[0].path == tmp_path / "child"
        assert store._roots[0].descriptor != store._output_fd
        assert store._reserved_bytes == 1024
        receipt = store.publish_raw("manifest.json", b"0123456789", stored_limit=10)
        assert type(receipt) is FileIdentity
        assert receipt.stored == ByteIdentity(
            10, hashlib.sha256(b"0123456789").hexdigest()
        )
        assert store.inventory().stored_bytes == 1034
        assert len(store.inventory().files) == 2
        with pytest.raises(ArtifactStoreError, match="peak"):
            store.publish_raw("overflow", b"x" * 6, stored_limit=6)
    finally:
        store.close()


@pytest.mark.parametrize(
    "fault", ["exists", "symlink", "fifo", "capacity", "entries", "fallocate", "fsync"]
)
def test_local_output_rejects_before_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    output = tmp_path / "child"
    if fault == "exists":
        output.mkdir()
        (output / "keep").write_bytes(b"keep")
    elif fault in ("symlink", "fifo"):
        parent = tmp_path / "bad"
        if fault == "symlink":
            parent.symlink_to(tmp_path, target_is_directory=True)
        else:
            os.mkfifo(parent)
        output = parent / "child"

    def fail(*args: object) -> Never:
        raise OSError("private")

    if fault in ("fallocate", "fsync"):
        monkeypatch.setattr(
            os, "posix_fallocate" if fault == "fallocate" else "fsync", fail
        )
    with pytest.raises(ArtifactStoreError):
        ArtifactStore.create_output(
            output=output,
            total_limit=1023 if fault == "capacity" else 10_000,
            terminal_bytes=1024,
            max_entries=0 if fault == "entries" else 10,
        )
    if fault == "exists":
        assert (output / "keep").read_bytes() == b"keep"


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("close_failure", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
def test_writer_traversal_tracks_all_acquisitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative: bool,
    close_failure: bool,
    interrupted: bool,
) -> None:
    nested = tmp_path / "one" / "two" / "three"
    nested.mkdir(parents=True)
    borrowed = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    primary = KeyboardInterrupt() if interrupted else OSError("open")
    real_open, real_close, real_dup = os.open, os.close, os.dup
    acquired: list[int] = []
    closed: list[int] = []
    faults: list[BaseException] = []

    def open_dir(
        name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if name == "three":
            raise primary
        fd = real_open(name, flags, mode, dir_fd=dir_fd)
        acquired.append(fd)
        return fd

    def dup(fd: int) -> int:
        result = real_dup(fd)
        acquired.append(result)
        return result

    def close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)
        if close_failure:
            error = OSError("close")
            faults.append(error)
            raise error

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", open_dir)
            patch.setattr(os, "dup", dup)
            patch.setattr(os, "close", close)
            with pytest.raises(BaseException) as caught:
                if relative:
                    store_module._open_relative_directory(
                        borrowed, ("one", "two", "three")
                    )
                else:
                    store_module._open_directory(nested)
        assert closed == list(reversed(acquired))
        assert ordered_leaves(caught.value) == (primary, *faults)
        assert stat.S_ISDIR(os.fstat(borrowed).st_mode)
    finally:
        real_close(borrowed)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
def test_scan_primary_and_all_nested_close_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool, interrupted: bool
) -> None:
    store = ArtifactStore.create_output(
        output=tmp_path / "output",
        total_limit=100_000,
        terminal_bytes=1024,
        max_entries=32,
    )
    if nested:
        directory = tmp_path / "output" / "one" / "two"
        directory.mkdir(parents=True)
        (directory / "payload").write_bytes(b"x")
    primary = KeyboardInterrupt() if interrupted else OSError("read")
    real_open, real_close, real_read = os.open, os.close, os.read
    owned: set[int] = set()
    close_errors: list[BaseException] = []
    closed: list[int] = []
    armed = False

    def open_fd(
        name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        fd = real_open(name, flags, mode, dir_fd=dir_fd)
        owned.add(fd)
        return fd

    def read(fd: int, size: int) -> bytes:
        nonlocal armed
        if not nested or Path(os.readlink(f"/proc/self/fd/{fd}")).name == "payload":
            armed = True
            raise primary
        return real_read(fd, size)

    def close(fd: int) -> None:
        real_close(fd)
        if fd in owned and armed:
            closed.append(fd)
            error = OSError("close")
            close_errors.append(error)
            raise error

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", open_fd)
            patch.setattr(os, "read", read)
            patch.setattr(os, "close", close)
            with pytest.raises(BaseException) as caught:
                store.publish_raw("manifest.json", b"{}", stored_limit=2)
            assert store._failed
            assert ordered_leaves(caught.value) == (primary, *close_errors)
            assert len(close_errors) >= (3 if nested else 1)
            assert len(closed) == len(set(closed))
    finally:
        store.close()


@pytest.mark.parametrize("fault", ["short", "zero", "write-close", "close", "unlink"])
def test_raw_publication_uses_tracked_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    store = ArtifactStore.create_output(
        output=tmp_path / "out", total_limit=10_000, terminal_bytes=1024, max_entries=10
    )
    real_write, real_close = os.write, os.close
    primary, secondary = OSError("write"), OSError("close")
    calls = 0

    def write(fd: int, data: bytes | memoryview) -> int:
        nonlocal calls
        calls += 1
        if fault == "short":
            return real_write(fd, data[:1])
        if fault == "zero":
            return 0
        raise primary

    def close(fd: int) -> None:
        real_close(fd)
        if stat.S_ISREG(os.stat(tmp_path / "out" / ".emend-stage-00000001").st_mode):
            raise secondary

    def fail_unlink(*args: object, **kwargs: object) -> Never:
        raise primary

    try:
        with monkeypatch.context() as patch:
            if fault in ("short", "zero", "write-close"):
                patch.setattr(os, "write", write)
            if fault in ("write-close", "close"):
                # Inventory closes before staging exists.
                def stage_close(fd: int) -> None:
                    if Path(os.readlink(f"/proc/self/fd/{fd}")).name.startswith(
                        ".emend-stage-"
                    ):
                        close(fd)
                    else:
                        real_close(fd)

                patch.setattr(os, "close", stage_close)
            if fault == "unlink":
                patch.setattr(os, "unlink", fail_unlink)
            if fault == "short":
                assert (
                    store.publish_raw("raw", b"abcdef", stored_limit=6).stored.bytes
                    == 6
                )
                assert calls == 6
            else:
                with pytest.raises(ArtifactStoreError) as caught:
                    store.publish_raw("raw", b"abcdef", stored_limit=6)
                if fault == "write-close":
                    assert ordered_leaves(caught.value) == (primary, secondary)
                assert store._failed and list((tmp_path / "out").glob(".emend-stage-*"))
                reserved = store._reserved_bytes
                with pytest.raises(ArtifactStoreError, match="disabled"):
                    store.publish_raw("after", b"x", stored_limit=1)
                assert store._reserved_bytes == reserved
    finally:
        store.close()
