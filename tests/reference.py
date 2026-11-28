"""Compare the native and Python ID streams, including ambiguous shortest paths."""

import itertools
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tokenizer import IntervalTokenizer


def frame(data):
    return struct.pack("<I", len(data)) + data


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        vocab = d / "vocab"
        vocab.write_bytes(b"".join(map(frame, [b"aa", b"ab", b"ba", b"bab"])))
        codec = IntervalTokenizer(vocab)
        rows = [b"", b"\xffab\0"] + [
            bytes(x) for n in range(1, 8) for x in itertools.product(b"ab", repeat=n)
        ]
        (d / "rows").write_bytes(b"".join(map(frame, rows)))
        subprocess.run(
            [ROOT / "encode", vocab, d / "rows", "blocks", d / "ids"], check=True
        )
        with (d / "ids").open("rb") as ids:
            for row in rows:
                (n,) = struct.unpack("<I", ids.read(4))
                tokens = struct.unpack(f"<{n}I", ids.read(4 * n))
                assert list(tokens) == codec.encode(row)
                assert codec.decode_bytes(tokens) == row
            assert not ids.read(1)
        print(f"native/Python token IDs agree on all {len(rows)} records")


if __name__ == "__main__":
    main()
