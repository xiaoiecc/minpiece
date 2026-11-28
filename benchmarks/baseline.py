"""Train a baseline with the configuration used for the published comparison."""

import argparse
import struct
from pathlib import Path


def records(path):
    with path.open("rb") as source:
        while header := source.read(4):
            (size,) = struct.unpack("<I", header)
            data = source.read(size)
            if len(data) != size:
                raise ValueError(f"truncated record in {path}")
            yield data


def train(model, data, workers, out):
    if model == "bp":
        from bytepiece import Trainer

        # Historical setting that produced 8192 multi-byte entries on the reported corpus.
        result = Trainer(
            max_vocab_size=8454, ensure_unicode=True, max_piece_length=36
        ).train(list(records(data)), workers=workers, verbose=False)
        result.to_tokenizer().save_binary(str(out))
        return sum(len(word) > 1 for word in result.pieces[0])

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        (row.decode("utf-8") for row in records(data)),
        trainers.BpeTrainer(
            vocab_size=8448,
            min_frequency=2,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tokenizer.save(str(out))
    return tokenizer.get_vocab_size() - 256


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["bp", "bpe"])
    parser.add_argument("data", type=Path)
    parser.add_argument("workers", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    count = train(args.model, args.data, args.workers, args.out)
    print(f"{count} multi-byte entries", flush=True)
