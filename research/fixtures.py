"""Create the two small, redistributable full-vocabulary timing corpora."""
import keyword
import random
import struct
import sysconfig
import tokenize
from collections import Counter
from pathlib import Path


def save(path, rows):
    with Path(path).open('wb') as f:
        for row in rows:
            f.write(struct.pack('<I',len(row)))
            f.write(row)


def main():
    rng=random.Random(123)
    rows=[]
    for g in range(5):
        size=5 if g%2==0 else 7
        for j in range(size):
            word=bytes(8*g+(j+t)%size for t in range(3))
            rows.extend([word]*(4+rng.randrange(3)))
    rng.shuffle(rows)
    save('cycles5.bin',rows)
    counts=Counter()
    for path in sorted(Path(sysconfig.get_path('stdlib')).glob('*.py')):
        with tokenize.open(path) as stream:
            for token in tokenize.generate_tokens(stream.readline):
                if token.type==tokenize.NAME and keyword.iskeyword(token.string):
                    counts[token.string]+=1
    save('keywords.bin',(word.encode() for word,count in sorted(counts.items()) for _ in range(count)))


if __name__=='__main__':main()
