"""Dependency-free reference codec for a Minpiece vocabulary."""

import struct
from pathlib import Path


class IntervalTokenizer:
    def __init__(self, path):
        self.pieces = [bytes([i]) for i in range(256)]
        with Path(path).open("rb") as stream:
            while header := stream.read(4):
                if len(header) != 4:
                    raise ValueError("truncated vocabulary header")
                (length,) = struct.unpack("<I", header)
                if length < 2:
                    raise ValueError("extra pieces must contain at least two bytes")
                piece = stream.read(length)
                if len(piece) != length:
                    raise ValueError("truncated vocabulary")
                self.pieces.append(piece)
        self.index = {piece: i for i, piece in enumerate(self.pieces)}
        if len(self.index) != len(self.pieces):
            raise ValueError("duplicate vocabulary entry")
        self.max_length = max(map(len, self.pieces))

    def encode(self, data):
        if isinstance(data, str):
            data = data.encode("utf-8")
        costs = [0]
        previous = []
        for end in range(1, len(data) + 1):
            best = costs[-1] + 1
            token = data[end - 1]
            # The native encoder prefers the longest final piece on equal cost.
            for length in range(2, min(self.max_length, end) + 1):
                index = self.index.get(data[end - length : end])
                if index is not None and costs[end - length] + 1 <= best:
                    best, token = costs[end - length] + 1, index
            costs.append(best)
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
