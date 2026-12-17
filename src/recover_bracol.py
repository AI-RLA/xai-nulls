"""Optional fallback: salvage BRACOL files from a truncated Mendeley archive.

The recommended route is src/build_bracol.py with the authors' Google Drive mirror. The Mendeley
release (https://data.mendeley.com/datasets/yy2k5y8mxg/1, CC-BY-4.0, DOI 10.17632/yy2k5y8mxg.1)
can arrive without its zip central directory, so `unzip` and Python's `zipfile` refuse it
("End-of-central-directory signature not found"). Every member still carries its own local file
header, so this script walks those headers and extracts whatever members are intact.

Input: data/bracol_raw/bracol.zip. Output: data/bracol_raw/extracted/.
Caveat: members cut off by the truncation are skipped with a warning.

Usage (CPU, ~1 min):
    python src/recover_bracol.py
"""
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "data" / "bracol_raw" / "bracol.zip"
OUT = ROOT / "data" / "bracol_raw" / "extracted"

LOCAL_HEADER = b"PK\x03\x04"
CENTRAL_HEADER = b"PK\x01\x02"
HEADER_STRUCT = "<HHHHHIIIHH"   # after the 4-byte signature
HEADER_LEN = struct.calcsize(HEADER_STRUCT)
# Bit 3 means "sizes live in a trailing data descriptor, not in this header". Recovering those
# needs a scan to the next signature; the archive is checked for them rather than guessed at.
FLAG_STREAMED = 0x08


def members(blob: bytes):
    """Yield (name, data) by walking local file headers from the front of the file."""
    pos = 0
    while True:
        pos = blob.find(LOCAL_HEADER, pos)
        if pos < 0:
            return
        (_, flags, method, _, _, _, comp_size, uncomp_size,
         name_len, extra_len) = struct.unpack_from(HEADER_STRUCT, blob, pos + 4)
        start = pos + 4 + HEADER_LEN
        name = blob[start:start + name_len].decode("utf-8", "replace")
        data_at = start + name_len + extra_len

        if flags & FLAG_STREAMED and not comp_size:
            # Sizes unknown up front: the member runs to the next header signature.
            nxt = blob.find(LOCAL_HEADER, data_at)
            cd = blob.find(CENTRAL_HEADER, data_at)
            end = min(x for x in (nxt, cd, len(blob)) if x > 0)
            comp_size = end - data_at

        payload = blob[data_at:data_at + comp_size]
        pos = data_at + comp_size

        if name.endswith("/"):
            continue
        try:
            data = zlib.decompress(payload, -15) if method == 8 else payload
        except zlib.error as e:
            print(f"[WARN] {name}: {e} - skipped", flush=True)
            continue
        if uncomp_size and len(data) != uncomp_size:
            print(f"[WARN] {name}: got {len(data)} bytes, header says {uncomp_size} - skipped",
                  flush=True)
            continue
        yield name, data


def main() -> None:
    if not ARCHIVE.exists():
        raise SystemExit(f"[ABORT] {ARCHIVE} not found")
    blob = ARCHIVE.read_bytes()
    print(f"[INFO] scanning {len(blob) / 1e6:.1f} MB for local file headers ...", flush=True)

    n, by_dir = 0, {}
    for name, data in members(blob):
        # Reject absolute paths and traversal before joining - a malformed archive should not be
        # able to write outside the output directory.
        rel = Path(name.replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts:
            print(f"[WARN] refusing unsafe path {name!r}")
            continue
        dest = OUT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        n += 1
        by_dir[str(rel.parent)] = by_dir.get(str(rel.parent), 0) + 1

    if not n:
        raise SystemExit("[ABORT] no members recovered - the archive is more damaged than this "
                         "handles")
    print(f"\n[OK] recovered {n} files -> {OUT}\n")
    for d, c in sorted(by_dir.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {c:6d}  {d}")


if __name__ == "__main__":
    main()
