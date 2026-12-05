"""Time complete training processes on one CPU, then score with one encoder."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import struct
import sys
import sysconfig
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def pack_python(directory):
    """Split top-level stdlib files by filename, keeping whole files together."""
    root = Path(sysconfig.get_paths()["stdlib"])
    files = [directory / f"python-{part}.bin" for part in ("train", "test")]
    with files[0].open("wb") as train, files[1].open("wb") as test:
        for source in sorted(root.glob("*.py")):
            digest = hashlib.sha256(source.name.encode()).digest()
            output = test if digest[0] < 52 else train
            for row in source.read_bytes().splitlines(keepends=True):
                output.write(struct.pack("<I", len(row)))
                output.write(row)
    return files


def run(a):
    cpu = str(min(os.sched_getaffinity(0)))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OMP_STACKSIZE": "256K",
           "MALLOC_ARENA_MAX": "1"}
    commands = {
        "github": [a.baseline.resolve()],
        "previous": [sys.executable, ROOT / "research/train_refined.py"],
        "new": [ROOT / "train"],
    }
    output = csv.writer(sys.stdout)
    output.writerow(["dataset", "trial", "trainer", "wall_s", "peak_KiB",
                     "pieces", "train_tokens", "heldout_tokens", "model_sha256"])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        datasets = [("mixed", a.train, a.test, a.budget)]
        if a.stdlib:
            datasets.append(("stdlib", *pack_python(work), a.budget))
        for name, train, test, budget in datasets:
            for trial in range(a.trials):
                names = list(commands)
                for trainer in names[trial % 3:] + names[:trial % 3]:
                    model = work / "new-model"
                    args = [*commands[trainer], train, str(budget), model, str(a.limit)]
                    start = time.perf_counter()
                    pid = os.posix_spawn("/usr/bin/taskset",
                                         ["taskset", "-c", cpu, *map(str, args)], env)
                    _, status, res = os.wait4(pid, 0)
                    elapsed = time.perf_counter() - start
                    if status:
                        raise RuntimeError(f"{trainer} failed: {status}")
                    counts = [
                        int(subprocess.check_output([ROOT / "encode", model, data,
                                                     "count", "-"]).split()[2])
                        for data in (train, test)
                    ]
                    blob = model.read_bytes()
                    p = pieces = 0
                    while (size := struct.unpack_from("<I", blob, p)[0]):
                        p += 4 + size
                        pieces += 1
                    assert blob[p + 4:p + 8] == b"MPF1"
                    output.writerow([name, trial + 1, trainer, round(elapsed, 4),
                                     res.ru_maxrss, pieces, *counts,
                                     hashlib.sha256(blob).hexdigest()])
                    sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "train", "test"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--budget", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--stdlib", action="store_true")
    run(parser.parse_args())
