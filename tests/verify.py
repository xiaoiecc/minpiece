"""Check deterministic output, the memory cap and the ordered failure path."""

import os
import struct
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as temp:
    d = Path(temp)
    dest = d / "trained"
    for rows in (
        [b"abba", b"baab"] * 16,
        [bytes(range(128, 180))] * 5,
        [b"xyZ"],
        [b"", b"x"],
    ):
        (d / "records").write_bytes(
            b"".join(struct.pack("<I", len(row)) + row for row in rows)
        )
        previous = None
        for n in (1, 3):
            subprocess.run(
                [root / "train", d / "records", "8", dest],
                env={**os.environ, "OMP_NUM_THREADS": str(n)},
                check=True,
            )
            actual = dest.read_bytes()
            if previous is not None:
                assert actual == previous
            previous = actual
    dest.write_bytes(b"pre-existing model")
    with (d / "huge").open("wb") as f:
        f.truncate(120_000_000)
    p = subprocess.run(
        [root / "train", d / "huge", "8192", dest], stderr=subprocess.PIPE
    )
    assert p.returncode != 0 and dest.read_bytes() == b"pre-existing model"
print("determinism, binary input and failure without model overwrite verified")
