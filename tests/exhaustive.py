"""Independent exhaustive comparison on all binary strings of lengths 3 through 6."""

import collections
import itertools
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def records(rows):
    return b"".join(struct.pack("<I", len(x)) + x for x in rows)


def parse(raw, vocab):
    cost = [0] + [len(raw)] * len(raw)
    for i in range(len(raw)):
        cost[i + 1] = min(cost[i + 1], cost[i] + 1)
        for word in vocab:
            if raw.startswith(word, i):
                cost[i + len(word)] = min(cost[i + len(word)], cost[i] + 1)
    return cost[-1]


def load(p):
    b = p.read_bytes()
    i = 0
    words = []
    while i < len(b):
        n = struct.unpack_from("<I", b, i)[0]
        i += 4
        if n == 0:
            assert b[i:i+4] == b"MPF1" and len(b) - i - 4 == 8 * (256 + len(words))
            break
        words.append(b[i : i + n])
        i += n
    return words


def check(exe):
    hist = {k: collections.Counter() for k in (1, 2)}
    example = None
    gap = 0
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for n in range(3, 7):
            for letters in itertools.product(b"ab", repeat=n):
                text = bytes(letters)
                rows = [text, text[::-1]]
                limit = 3
                pool = {
                    r[i : i + l]
                    for r in rows
                    for l in range(2, limit + 1)
                    for i in range(len(r) - l + 1)
                }
                for k in (1, 2):
                    target = min(
                        sum(parse(r, v) for r in rows)
                        for v in itertools.combinations(pool, min(k, len(pool)))
                    )
                    (root / "data").write_bytes(records(rows))
                    subprocess.run(
                        [exe, root / "data", str(k), root / "vocab", str(limit)],
                        check=True,
                        stderr=subprocess.DEVNULL,
                    )
                    v = load(root / "vocab")
                    assert len(v) <= k and all(2 <= len(w) <= limit for w in v)
                    actual = sum(parse(r, v) for r in rows)
                    assert actual >= target
                    hist[k][actual - target] += 1
                    if k == 1:
                        assert actual == target
                    if actual - target > gap:
                        example = [
                            text.decode(),
                            k,
                            target,
                            actual,
                            [w.decode() for w in v],
                        ]
                        gap = actual - target
    print(
        json.dumps(
            dict(
                cases=sum(sum(h.values()) for h in hist.values()),
                regret=hist,
                example=example,
            )
        )
    )


if __name__ == "__main__":
    check(sys.argv[1])
