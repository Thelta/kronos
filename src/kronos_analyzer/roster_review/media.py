"""Byte-range file serving for the review page's evidence.

``BaseHTTPRequestHandler`` has no notion of ``Range:``. Without one, a browser
asked to seek a 260MB mp4 to 4:21 must download every byte from zero first, and
the reviewer waits minutes for evidence they wanted to glance at. All 147 source
videos are faststart (``ftyp`` then ``moov``), so ranges are the only missing
piece: with them the player fetches the index and then just the segment around
the seek target.

The parsing is kept here, pure and free of any HTTP object, because the
interesting cases -- a suffix range, an open-ended range, a range that starts
past the end of the file -- are exactly the ones that are tedious to trigger
through a live server and trivial to state as values.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Chosen over "serve whatever was asked for": a media player will happily ask
# for the whole remaining file on an open-ended range, and answering that from
# one 260MB read would hold the whole video in memory per request. The player
# re-asks for the next window as it plays.
CHUNK = 1 << 20

CONTENT_TYPES = {
    ".mp4": "video/mp4",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


@dataclass(frozen=True, slots=True)
class ByteRange:
    """A resolved, inclusive byte range within a file of known size."""

    start: int
    end: int          # inclusive, as in the HTTP header
    size: int         # total file size

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    @property
    def content_range(self) -> str:
        return f"bytes {self.start}-{self.end}/{self.size}"


def content_type_for(path: str | Path) -> str:
    return CONTENT_TYPES.get(Path(path).suffix.lower(), "application/octet-stream")


def parse_range(header: str | None, size: int) -> ByteRange | None | str:
    """Resolve a ``Range:`` header against a file size.

    Returns a :class:`ByteRange` for a satisfiable single range, ``None`` when
    there is no range to honour (no header, or a unit this server does not
    speak -- both mean "send the whole thing, 200"), and the string
    ``"unsatisfiable"`` when the client asked for something outside the file,
    which is a 416 and not a 200.

    Multi-range requests are answered with the first range rather than a
    ``multipart/byteranges`` body. No browser media element sends them, and
    honouring the first range is a valid, if partial, response -- whereas
    ignoring the header entirely would send 200 with a full body that the client
    would have to discard.
    """
    if not header:
        return None
    header = header.strip()
    unit, _, spec = header.partition("=")
    if unit.strip().lower() != "bytes" or not spec.strip():
        return None
    first = spec.split(",")[0].strip()
    start_text, sep, end_text = first.partition("-")
    if not sep:
        return None
    try:
        if not start_text:
            # `bytes=-500`: the LAST 500 bytes, not the first. A suffix longer
            # than the file is legal and means the whole file.
            suffix = int(end_text)
            if suffix <= 0:
                return "unsatisfiable"
            start, end = max(0, size - suffix), size - 1
        else:
            start = int(start_text)
            end = int(end_text) if end_text else size - 1
    except ValueError:
        return None
    if size == 0 or start >= size or start < 0 or end < start:
        return "unsatisfiable"
    return ByteRange(start=start, end=min(end, size - 1), size=size)


def read_slice(path: str | Path, span: ByteRange) -> bytes:
    """Read one range off disk, capped at :data:`CHUNK`.

    The cap is why the caller must use the returned length for
    ``Content-Length`` and ``Content-Range`` rather than the requested one: a
    206 whose body is shorter than its declared length hangs the player.
    """
    length = min(span.length, CHUNK)
    with open(path, "rb") as handle:
        handle.seek(span.start)
        return handle.read(length)


__all__ = [
    "CHUNK",
    "ByteRange",
    "content_type_for",
    "parse_range",
    "read_slice",
]
