# Minpiece

[中文说明](README.zh-CN.md)

Minpiece learns a byte vocabulary under a fixed budget. Its objective is the number of tokens needed to represent the training records. Every token costs one, every byte is representable, and tokens stay inside record boundaries. With a vocabulary in hand, the encoder finds the shortest token sequence for each record.

Training takes a budget `K` for **extra pieces**, in addition to the 256 single-byte tokens. Each learned piece has at most `L` bytes (default 24). With one extra piece the trainer finds a global optimum. At larger budgets it searches and prunes a pool of repeated byte strings.

## Train on your files

Build on 64-bit little-endian Linux with GCC, OpenMP and GNU Make. Python 3.9+ runs the packing tool, reference codec and tests. The native trainer and encoder have no Python dependency.

```sh
git clone https://github.com/xiaoiecc/minpiece.git
cd minpiece
make -j
python3 tools/pack.py --lines corpus.bin README.md train.cpp
./train corpus.bin 128 model.vocab
./encode model.vocab corpus.bin blocks ids.bin
./decode model.vocab ids.bin recovered.bin
cmp corpus.bin recovered.bin
```

Replace the two input paths with your own files. The packer defaults to one record per file. With `--lines`, each LF-terminated line and any final unterminated line become separate records, preserving the original bytes. Training produces one shared vocabulary across all records. To allow pieces up to 48 bytes, run `./train corpus.bin 128 model.vocab 48`. Setting `K=0` gives the byte alphabet.

To count tokens without writing IDs, run `./encode model.vocab corpus.bin count -`. To use the vocabulary directly from Python, the reference implementation produces the same token IDs as the native encoder.

```python
from tokenizer import IntervalTokenizer

codec = IntervalTokenizer("model.vocab")
data = "你好，Minpiece！".encode()
ids = codec.encode(data)
assert codec.decode_bytes(ids) == data
```

## How it works

For a record of length $n$, make a vertex at each byte boundary. A piece spanning positions $i$ to $j$ supplies an edge of cost one. The native encoder enumerates matching suffixes with an Aho–Corasick automaton. At each boundary it keeps a path with the fewest tokens. Among such paths it maximizes the sum of `log1p(count[id])` over the entire path. Candidates within an absolute tolerance of `1e-10` of the best score are resolved by the smallest final token ID.

For example, `ab | c` and `a | bc` both encode `abc` in two tokens. Their scores compare the products `(1 + count[ab]) * (1 + count[c])` and `(1 + count[a]) * (1 + count[bc])`. Either split can win. The trainer obtains the counts in one extra pass over the training records after fixing the vocabulary. This pass starts with zero counts and resolves equal-length paths by the smallest final ID. Counts include the single-byte tokens and stay fixed at encoding time.

For $K=1$, a piece of length $l$ saves exactly $(l-1)r$ tokens, where $r$ is the maximum number of disjoint occurrences across the records. Equal-length occurrences can be selected greedily in start order. The trainer groups occurrences by their byte prefix, evaluates this objective and takes a maximizer.

For $K>1$, the trainer discovers repeated strings in two-byte suffix buckets. It ranks candidates by frequency and bounds the pool using the vocabulary budget. For valid UTF-8 input, discovery favors character boundaries and allows certain partial characters. Binary input can use arbitrary byte boundaries. The 256 byte tokens remain available throughout.

The trainer then finds a shortest path for each record. For each learned edge on that path, it computes the extra cost of routing around that occurrence. It sums these costs by piece and prunes in batches, crediting surviving pieces that can replace a removed one. A per-position cache and suffix links let later passes reuse matches. Removing several occurrences or pieces at once can change the best path, so the resulting vocabulary is heuristic. The exhaustive test reaches the optimum in 120/120 small cases at $K=1$ and 89/120 at $K=2$.

## Resource limits and tests

The training process limits its virtual address space to 100,000,000 bytes on Linux (or an existing lower limit). The input bytes, working arrays and thread stacks all count toward the limit. Large corpora, long individual records or many threads can cause training to fail. Use the `./train` launcher for its allocator and OpenMP stack settings. To control concurrency, set e.g. `OMP_NUM_THREADS=4`. The output vocabulary is replaced only after training and writing succeed.

```sh
make test
```

Tests cover byte round trips, agreement between the C++ and Python token IDs, record and length limits, empty and binary data, model equality across thread counts, and small exhaustive vocabulary searches.

## Benchmark

A mixed Chinese/English fiction and Python source holdout contained 2,354,521 bytes across 27,153 records. All three implementations learned 8,192 multi-byte entries. Training used 9,412,610 bytes. The timings below predate frequency collection. Wall times are medians of three runs. Peak RSS is the maximum observed in the three 9-CPU runs, in decimal MB.

| Tokenizer | Held-out tokens ↓ | Train, 1 CPU | Train, 9 CPUs | Peak RSS, 9 CPUs |
| --- | ---: | ---: | ---: | ---: |
| Minpiece | 580,056 | 9.46 s | 3.57 s | 53.47 MB |
| BytePiece 0.8.0 | 646,441 | 4.57 s | 1.74 s | 245.50 MB |
| Hugging Face byte-level BPE 0.22.1 | 605,224 | 12.33 s | 23.45 s | 886.28 MB |

Minpiece used 10.27% fewer tokens than BytePiece and 4.16% fewer than BPE on this holdout. BytePiece trained fastest at both CPU allocations. The comparison uses each implementation's encoder and different piece-length settings. Token count measures sequence length. The serialized ID stream uses four bytes per ID.

[Benchmark protocol, limitations and reproduction commands](benchmarks/README.md) · [Raw training measurements](benchmarks/timing.csv)

## File formats

A corpus is a sequence of unsigned 32-bit little-endian byte lengths followed by the raw bytes of each record. A vocabulary starts with the same framing for its extra pieces. IDs 0–255 are the corresponding bytes, followed by learned pieces in file order. New vocabularies end with a zero 32-bit length, the four ASCII bytes `MPF1`, and one unsigned 64-bit little-endian training count per token in ID order.

Current readers also accept legacy vocabularies ending immediately after the last piece. Their counts default to zero, so tied encodings can differ from older releases. Previously encoded IDs still decode to the same bytes. Use the updated tools to read newly trained vocabularies. The encoded stream continues to store a 32-bit token count per record followed by that many 32-bit IDs, all little-endian. Empty corpus and empty record are distinct.

[MIT License](LICENSE)
