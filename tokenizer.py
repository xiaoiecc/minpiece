"""Dependency-free reference codec for a Minpiece vocabulary."""

import math
import struct
from pathlib import Path


class IntervalTokenizer:
    def __init__(self, path):
        self.pieces = [bytes([i]) for i in range(256)]
        self.counts = None
        with Path(path).open("rb") as stream:
            while header := stream.read(4):
                if len(header) != 4:
                    raise ValueError("truncated vocabulary header")
                (length,) = struct.unpack("<I", header)
                if length == 0:
                    if stream.read(4) != b"MPF1":
                        raise ValueError("invalid Minpiece frequency trailer")
                    size = len(self.pieces)
                    payload = stream.read(size * 8)
                    if len(payload) != size * 8 or stream.read(1):
                        raise ValueError("invalid Minpiece frequency table length")
                    self.counts = list(struct.unpack(f"<{size}Q", payload))
                    break
                if length < 2:
                    raise ValueError("extra pieces must contain at least two bytes")
                piece = stream.read(length)
                if len(piece) != length:
                    raise ValueError("truncated vocabulary")
                self.pieces.append(piece)
        if self.counts is None:
            self.counts = [0] * len(self.pieces)
        self.weights = [math.log1p(count) for count in self.counts]
        self.index = {piece: i for i, piece in enumerate(self.pieces)}
        if len(self.index) != len(self.pieces):
            raise ValueError("duplicate vocabulary entry")
        self.max_length = max(map(len, self.pieces))

    def encode(self, data):
        if isinstance(data, str):
            data = data.encode("utf-8")
        costs = [0]
        scores = [0.0]
        previous = []
        for end in range(1, len(data) + 1):
            byte = data[end - 1]
            best = costs[-1] + 1
            candidates = [(byte, scores[-1] + self.weights[byte])]
            for length in range(2, min(self.max_length, end) + 1):
                start = end - length
                cost = costs[start] + 1
                if cost > best:
                    continue
                index = self.index.get(data[start:end])
                if index is None:
                    continue
                if cost < best:
                    best = cost
                    candidates.clear()
                candidates.append((index, scores[start] + self.weights[index]))
            peak = max(score for _, score in candidates)
            token, score = min(item for item in candidates if peak - item[1] <= 1e-10)
            costs.append(best)
            scores.append(score)
            previous.append(token)
        result = []
        end = len(data)
        while end:
            token = previous[end - 1]
            result.append(token)
            end -= len(self.pieces[token])
        return result[::-1]

    def decode_bytes(self, ids):
        def lookup(token):
            if not 0 <= token < len(self.pieces):
                raise ValueError("invalid token ID")
            return self.pieces[token]

        return b"".join(lookup(token) for token in ids)
