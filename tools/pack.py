"""Frame each input file (or each LF-delimited line) as one training record."""

import argparse
import os
import shutil
import struct
from pathlib import Path


def pack(output, files, lines=False):
    # Exclusive creation protects source files and existing corpora.
    with output.open("xb") as target:
        try:
            for path in files:
                with path.open("rb") as source:
                    if lines:
                        for line in source:
                            target.write(struct.pack("<I", len(line)))
                            target.write(line)
                    else:
                        size = os.fstat(source.fileno()).st_size
                        target.write(struct.pack("<I", size))
                        start = target.tell()
                        shutil.copyfileobj(source, target)
                        if target.tell() - start != size:
                            raise OSError(f"{path} changed size while being packed")
        except BaseException:
            output.unlink()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lines", action="store_true", help="one record per line, preserving LF"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    pack(args.output, args.files, args.lines)
