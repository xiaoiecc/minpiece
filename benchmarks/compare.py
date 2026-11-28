"""Run the published equal-CPU training protocol on a pair of UTF-8 record files."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from baseline import records

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tokenizer import IntervalTokenizer


def train(name, data, model, cpus):
    n = len(cpus)
    args = (
        [ROOT / "train", data, "8192", model]
        if name == "minpiece"
        else [
            sys.executable,
            ROOT / "benchmarks/baseline.py",
            name,
            data,
            str(n),
            model,
        ]
    )
    env = {
        **os.environ,
        "OMP_NUM_THREADS": str(n),
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": str(n),
        "TOKENIZERS_PARALLELISM": "true" if n > 1 else "false",
    }
    start = time.perf_counter()
    pid = os.fork()
    if pid == 0:
        try:
            os.sched_setaffinity(0, cpus)
            os.dup2(2, 1)  # leave stdout free for CSV
            os.execve(args[0], args, env)
        finally:
            os._exit(127)
    _, status, usage = os.wait4(pid, 0)
    wall = time.perf_counter() - start
    if os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError(f"{name} training failed on {n} CPU(s)")
    return round(wall, 3), round(usage.ru_utime + usage.ru_stime, 3), usage.ru_maxrss


def score(name, model, test):
    if name == "minpiece":
        count = int(
            subprocess.check_output(
                [ROOT / "encode", model, test, "count", "-"], text=True
            ).split()[2]
        )
        return count, len(IntervalTokenizer(model).pieces) - 256
    if name == "bp":
        from bytepiece import Tokenizer

        tokenizer = Tokenizer(model.read_bytes())
        return sum(len(tokenizer.encode(row)) for row in records(test)), sum(
            len(tokenizer.id_to_piece(i)) > 1 and not tokenizer.is_special_token_id(i)
            for i in range(tokenizer.vocab_size)
        )
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model))
    return sum(
        len(tokenizer.encode(row.decode("utf-8")).ids) for row in records(test)
    ), tokenizer.get_vocab_size() - 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--cpus", nargs="+", type=int, default=[1, 9])
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    allowed = sorted(os.sched_getaffinity(0))
    if args.trials < 1 or any(n < 1 or n > len(allowed) for n in args.cpus):
        parser.error(
            f"positive trial count and CPU counts between 1 and {len(allowed)} required"
        )
    jobs = [(name, n) for n in args.cpus for name in ("minpiece", "bp", "bpe")]
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "trial",
            "model",
            "cpu_limit",
            "wall_seconds",
            "cpu_seconds",
            "rss_KiB",
            "model_sha256_prefix",
            "held_out_tokens",
            "multi_byte_entries",
        ]
    )
    # Run scores after all timed training jobs; each distinct model gets its own score.
    with tempfile.TemporaryDirectory() as folder:
        results = []
        saved = {}
        for trial in range(args.trials):
            for name, n in reversed(jobs) if trial % 2 else jobs:
                path = Path(folder) / f"{trial}-{name}-{n}"
                timing = train(name, args.train, path, allowed[:n])
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                saved.setdefault((name, digest), path)
                results.append((trial, name, n, timing, digest))
        scores = {key: score(key[0], path, args.test) for key, path in saved.items()}
        for trial, name, n, timing, digest in results:
            writer.writerow(
                [trial, name, n, *timing, digest[:16], *scores[name, digest]]
            )


if __name__ == "__main__":
    main()
