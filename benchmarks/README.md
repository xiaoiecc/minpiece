# Comparing training at equal CPU allocations

## Current results

AMD EPYC 9V74, GCC 14.2, Python 3.12.16. CPU allocations, model settings and timing boundaries follow the protocol below. Peak memory is the largest RSS in three fresh processes per allocation, in MiB (1,048,576 bytes). The 100 MB address-space cap applies only to Minpiece training.

| Tokenizer | 1 CPU (s) | 1 CPU peak MiB | 9 CPUs (s) | 9 CPUs peak MiB | Held-out tokens |
| --- | --- | --- | --- | --- | --- |
| Minpiece | 3.281 | 39.3 | 1.772 | 45.4 | 580,005 |
| BytePiece 0.8.0 | 3.418 | 247.7 | 0.821 | 231.8 | 646,441 |
| HF byte-level BPE 0.22.1 | 10.848 | 695.3 | 7.711 | 848.5 | 605,224 |

[Per-run timings, CPU time, vocabulary sizes and model hashes](current-timing.csv) · [Single-core comparison of three Minpiece versions on two corpora](../research/compiled-training.md)

## Data

The original study used the final roughly 20% of each of nine Chinese and English fiction files for evaluation. For pytest 8.4.2, whole Python files were assigned to one split, grouping identical content by SHA-256. Training and scoring used line records. The holdout shares book titles with the training split and was used in project development. These results describe that particular split.

| Input | Records | Payload bytes | SHA-256 of framed file |
| --- | ---: | ---: | --- |
| Training | 110,891 | 9,412,610 | `364fc6ec27e39566bf4d6b71a0dc107b4aae1b763c5f41478433827597bb5f59` |
| Holdout | 27,153 | 2,354,521 | `e9239a4bb27a038ab597070af863d8c58579044687a8717cffba4e880e51277a` |

The novels and trained vocabularies are excluded from the distribution. The runner accepts your own UTF-8 files packed by the public tool. Reproducing the historical tables requires the original framed inputs and the pre-frequency implementation at commit `91d9634`.

## Historical protocol (91d9634)

Linux on an Intel Xeon Platinum 8573C, GCC 14.2 with `-O3 -march=native`, Python 3.12.14. Each worker process was pinned to the same one or nine logical CPUs. OpenMP, BytePiece workers and Rayon thread counts followed that allocation. With a single CPU the BPE adapter disabled tokenizer parallelism.

| Implementation | Vocabulary settings | Encoding |
| --- | --- | --- |
| Minpiece | 256 bytes + up to 8,192 learned pieces, maximum 24 bytes | Minimum token count |
| BytePiece 0.8.0 | `max_vocab_size=8454` yielded 8,192 multi-byte entries on this input, `ensure_unicode=True`, `max_piece_length=36` | Native BytePiece on raw UTF-8 bytes |
| Hugging Face tokenizers 0.22.1 | 8,448 total entries, byte-level alphabet, minimum frequency 2, default maximum token length | Native BPE, no regex splitting, no added prefix space |

Each timed job started a fresh process and ended when it had read the records and written its model. This includes Python startup, imports and input adaptation for the two Python front ends. Build and held-out encoding time are excluded. The file cache was warm. Three rounds alternated forward and reverse order. Only Minpiece applied a 100,000,000-byte virtual-address limit. RSS in the CSV is in KiB. Multiplying by 1,024 yields bytes.

The extra-piece count was matched on the historical corpus. On a different input, a trainer may emit fewer pieces or the BytePiece count may differ. The runner reports the realized counts. Different token-length limits, input adapters and encoding rules also affect the comparison.

[Raw timings](timing.csv) use `our` for Minpiece, `bp` for BytePiece and `bpe` for byte-level BPE. For both CPU allocations the held-out token counts were 580,056, 646,441 and 605,224, respectively. Model hashes in the raw table are comparable across runs of the same program.

## Reproduce with the current checkout

From the repository root, with the two optional baseline packages installed in a Python environment:

```sh
make
python3 -m pip install bytepiece==0.8.0 tokenizers==0.22.1
python3 tools/pack.py --lines train.bin /path/to/training-files/*.txt
python3 tools/pack.py --lines test.bin /path/to/held-out-files/*.txt
python3 benchmarks/compare.py train.bin test.bin > results.csv
```

On a smaller machine, pass e.g. `--cpus 1 4`. Set `--trials 1` for a smoke test. The parent measures wall time, child CPU time and peak RSS. After all timed jobs, it loads the saved models to count held-out tokens. If a program fails, the runner exits with an error.
