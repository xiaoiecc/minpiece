import random
import subprocess
import tempfile
from pathlib import Path

from exhaustive import load, records

root = Path(__file__).resolve().parents[1]
rng = random.Random(159)
with tempfile.TemporaryDirectory() as folder:
    p = Path(folder)
    samples = [
        b"",
        bytes(range(256)),
        rng.randbytes(301),
        b"ab" * 170,
        b"\0" * 280,
        "你好，世界！".encode() * 23,
    ]
    (p / "source").write_bytes(records(samples + samples))
    for maxlen in (1, 2, 24, 85, 86, 257, 4096):
        subprocess.run(
            [root / "train", p / "source", "12", p / "vocab", str(maxlen)],
            check=True,
            stderr=subprocess.DEVNULL,
        )
        vocab = load(p / "vocab")
        assert len(vocab) == len(set(vocab)) <= 12 and all(
            2 <= len(w) <= maxlen for w in vocab
        )
        subprocess.run(
            [root / "encode", p / "vocab", p / "source", "blocks", p / "ids"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [root / "decode", p / "vocab", p / "ids", p / "out"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        assert (p / "source").read_bytes() == (p / "out").read_bytes()
    subprocess.run(
        [root / "train", p / "source", "12", p / "default"],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [root / "train", p / "source", "12", p / "withlimit", "24"],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    assert (p / "default").read_bytes() == (p / "withlimit").read_bytes()
    for rows in ([], [b""], [b"", b"x", b""]):
        (p / "source").write_bytes(records(rows))
        subprocess.run(
            [root / "train", p / "source", "0", p / "vocab"],
            check=True,
            stderr=subprocess.DEVNULL,
        )
        assert not load(p / "vocab")
print("length, budget, binary, empty-input and roundtrip checks passed")
