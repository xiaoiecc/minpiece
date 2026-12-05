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

The default trainer counts shared prefixes in radix buckets. It compiles record matches into a reversed interval graph, scores pieces on shortest paths, and removes coarse batches. At the vocabulary budget it proposes one-for-one exchanges. Words that cannot cross a boundary split the objective into independent spans. The trainer folds single-exchange spans into scalar costs and re-evaluates shared spans only for exchanges that touch them. It accepts a pair only if it reduces the actual training token count. The candidate pool, ranking and stopping rule are heuristic. Exhaustive tests reach the optimum in 120/120 small cases at $K=1$ and 88/120 at $K=2$.

[End-to-end algorithm, benchmark and reproduction instructions](research/compiled-training.md)

## Resource limits and tests

The training process limits its virtual address space to 100,000,000 bytes on Linux (or an existing lower limit). The input bytes, working arrays and thread stacks all count toward the limit. Large corpora, long individual records or many threads can cause training to fail. Use the `./train` launcher for its allocator and OpenMP stack settings. To control concurrency, set e.g. `OMP_NUM_THREADS=4`. The output vocabulary is replaced only after training and writing succeed.

```sh
make test
```

Tests cover byte round trips, agreement between the C++ and Python token IDs, record and length limits, empty and binary data, model equality across thread counts, and small exhaustive vocabulary searches.

## End-to-end training

All versions use one logical CPU, 8,192 extra entries and a 24-byte limit. Times are three-run medians from process startup through model output. Memory is maximum process RSS. The mixed split informed development. The standard library split holds out entire files.

| Corpus | Trainer | Train (s) | Peak MiB | Train tokens | Held-out tokens |
| --- | --- | --- | --- | --- | --- |
| Fiction + pytest | 5029d29 | 7.894 | 48.1 | 2,196,123 | 581,241 |
| Fiction + pytest | Previous refit | 6.969 | 43.2 | 2,195,181 | 581,062 |
| Fiction + pytest | Current | 3.118 | 39.3 | 2,191,478 | 580,005 |
| Python stdlib | 5029d29 | 4.906 | 32.0 | 746,631 | 131,527 |
| Python stdlib | Previous refit | 4.354 | 25.6 | 744,748 | 131,286 |
| Python stdlib | Current | 2.757 | 27.7 | 746,787 | 132,063 |

Training is faster on both corpora. Relative to 5029d29, the current model uses 1,236 fewer held-out tokens on the mixed corpus and 536 more on the standard library.

### Cross-tokenizer comparison on the mixed corpus

| Tokenizer | 1 CPU (s) | 1 CPU peak MiB | 9 CPUs (s) | 9 CPUs peak MiB | Held-out tokens |
| --- | --- | --- | --- | --- | --- |
| Minpiece | 3.281 | 39.3 | 1.772 | 45.4 | 580,005 |
| BytePiece 0.8.0 | 3.418 | 247.7 | 0.821 | 231.8 | 646,441 |
| HF byte-level BPE 0.22.1 | 10.848 | 695.3 | 7.711 | 848.5 | 605,224 |

All three learned 8,192 multi-byte entries. Each uses its native encoder, with different piece-length and segmentation rules. Token counts measure sequence length.

[Protocol / 复跑说明](benchmarks/README.md) · [Minpiece CSV](research/compiled-training.csv) · [BytePiece / BPE CSV](benchmarks/current-timing.csv)

## File formats

A corpus is a sequence of unsigned 32-bit little-endian byte lengths followed by the raw bytes of each record. A vocabulary starts with the same framing for its extra pieces. IDs 0–255 are the corresponding bytes, followed by learned pieces in file order. New vocabularies end with a zero 32-bit length, the four ASCII bytes `MPF1`, and one unsigned 64-bit little-endian training count per token in ID order.

Current readers also accept legacy vocabularies ending immediately after the last piece. Their counts default to zero, so tied encodings can differ from older releases. Previously encoded IDs still decode to the same bytes. Use the updated tools to read newly trained vocabularies. The encoded stream continues to store a 32-bit token count per record followed by that many 32-bit IDs, all little-endian. Empty corpus and empty record are distinct.

[MIT License](LICENSE)
