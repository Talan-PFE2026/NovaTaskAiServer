from __future__ import annotations

import pytest

from app.retrieval.service import (
    AttachmentTooLargeError,
    _read_capped_stream,
)


def test_read_capped_stream_accumulates_bytes_within_limit() -> None:
    chunks = [b"abc", b"def", b"ghi"]
    assert _read_capped_stream(chunks, max_bytes=100) == b"abcdefghi"


def test_read_capped_stream_returns_empty_for_no_chunks() -> None:
    assert _read_capped_stream([], max_bytes=10) == b""


def test_read_capped_stream_ignores_empty_chunks() -> None:
    chunks = [b"", b"hello", b""]
    assert _read_capped_stream(chunks, max_bytes=10) == b"hello"


def test_read_capped_stream_raises_when_total_exceeds_cap() -> None:
    chunks = [b"a" * 6, b"b" * 6]  # 12 total, cap 10
    with pytest.raises(AttachmentTooLargeError) as exc_info:
        _read_capped_stream(chunks, max_bytes=10)
    assert exc_info.value.observed_bytes == 12
    assert exc_info.value.max_bytes == 10


def test_read_capped_stream_raises_on_single_oversized_chunk() -> None:
    chunks = [b"x" * 25]
    with pytest.raises(AttachmentTooLargeError) as exc_info:
        _read_capped_stream(chunks, max_bytes=10)
    assert exc_info.value.observed_bytes == 25


def test_read_capped_stream_aborts_eagerly_without_consuming_remainder() -> None:
    """The cap must trip on the first chunk that exceeds the limit; later
    chunks (which would represent more memory) must not be touched."""
    consumed: list[bytes] = []

    def _generator():
        # 11 bytes, exceeds cap
        consumed.append(b"x" * 11)
        yield b"x" * 11
        # Should never run
        consumed.append(b"never")
        yield b"never"

    with pytest.raises(AttachmentTooLargeError):
        _read_capped_stream(_generator(), max_bytes=10)

    assert consumed == [b"x" * 11], "Generator should not yield past the first oversized chunk."
