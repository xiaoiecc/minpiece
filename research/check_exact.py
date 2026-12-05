"""Cross-check every vocabulary on small binary instances, including full search."""
import itertools
import random
import struct
import subprocess
import tempfile
from pathlib import Path
from exact_exchange import load, polynomial, solve, table_cost

HERE=Path(__file__).resolve().parent


def shortest(row,words):
    d=[0]
    for j in range(1,len(row)+1):
        d.append(1+min([d[j-1]]+[d[j-len(w)] for w in words if row[:j].endswith(w)]))
    return d[-1]


def main():
    rng=random.Random(20261205)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        for trial in range(50):
            rows=[bytes(rng.choice((0,255)) for _ in range(rng.randrange(2,7))) for _ in range(3)]
            raw=b''.join(struct.pack('<I',len(row))+row for row in rows)
            (p/'records').write_bytes(raw)
            subprocess.run([HERE/'tables','--all',p/'records',str(trial%5),'3',p/'words',p/'factors'],check=True,stderr=subprocess.DEVNULL)
            n,k,f=load(p/'factors')
            pool=[bytes.fromhex(line.split()[1]) for line in (p/'words').read_text().splitlines()]
            c=polynomial(f)
            reference=None
            for ids in itertools.combinations(range(n),k):
                mask=sum(1<<i for i in ids)
                count=sum(shortest(row,[pool[i] for i in ids]) for row in rows)
                assert count==table_cost(f,mask)==sum(a for m,a in c.items() if (m&mask)==m)
                reference=count if reference is None else min(count,reference)
            value,mask=solve(n,k,c)
            assert value==reference and mask.bit_count()==k
    print('50 full-vocabulary cases verified against direct segmentation and exhaustive choice')


if __name__=='__main__':main()
