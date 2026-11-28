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
        pieces = b"".join(map(frame, [b"aa", b"ab", b"ba", b"bab"]))
        rows = [b"", b"\xffab\0"] + [
            bytes(x) for n in range(1, 8) for x in itertools.product(b"ab", repeat=n)
        ]
        (d / "rows").write_bytes(b"".join(map(frame, rows)))
        # aba -> [ab, a] or [a, ba]. With a true tie the base-byte ID wins.
        for favored, expected in [(None, [257, 97]), (257, [257, 97]), (258, [97, 258])]:
            counts = [0] * 260
            if favored is not None:
                counts[favored] = 2**63
            trailer = frame(b"") + b"MPF1" + struct.pack("<260Q", *counts)
            vocab.write_bytes(pieces + (trailer if favored is not None else b""))
            codec = IntervalTokenizer(vocab)
            assert codec.encode(b"aba") == expected
            assert codec.encode(b"bab") == [259]  # one rare token beats two frequent ones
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
            subprocess.run([ROOT / "decode", vocab, d / "ids", d / "restored"], check=True)
            assert (d / "restored").read_bytes() == (d / "rows").read_bytes()

        # A count difference of one at this magnitude changes log1p by < 1e-10.
        counts = [0] * 260
        counts[257], counts[258] = 2**34, 2**34 + 1
        vocab.write_bytes(pieces + bytes(4) + b"MPF1" + struct.pack("<260Q", *counts))
        assert IntervalTokenizer(vocab).encode(b"aba") == [257, 97]
        (d / "near").write_bytes(frame(b"aba"))
        subprocess.run([ROOT / "encode", vocab, d / "near", "blocks", d / "near.ids"], check=True)
        assert (d / "near.ids").read_bytes() == struct.pack("<III", 2, 257, 97)

        # ID streams encoded by a previous version can use its old longest-final tie.
        vocab.write_bytes(pieces)
        (d / "old.ids").write_bytes(struct.pack("<III", 2, 97, 258))
        subprocess.run([ROOT / "decode", vocab, d / "old.ids", d / "old.rows"], check=True)
        assert (d / "old.rows").read_bytes() == frame(b"aba")

        for tail in (frame(b""), frame(b"") + b"BAD!", trailer[:-1], trailer + b"x"):
            vocab.write_bytes(pieces + tail)
            try:
                IntervalTokenizer(vocab)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted corrupt frequency trailer")
            for command in ([ROOT / "encode", vocab, d / "rows", "blocks", d / "ids"],
                            [ROOT / "decode", vocab, d / "ids", d / "restored"]):
                assert subprocess.run(command).returncode != 0
        print(f"native/Python token IDs agree on all {len(rows)} records")


if __name__ == "__main__":
    main()
