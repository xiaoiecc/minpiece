"""Train an experimental Minpiece vocabulary, or exactly refit a supplied base."""
import argparse
from math import isqrt
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import tempfile
from exact_exchange import load, polynomial, solve, table_cost

ROOT = Path(__file__).resolve().parents[1]


def run(corpus, budget, output, limit, base=None):
    # Apply the repository's decimal 100 MB virtual-address limit to all stages.
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = 100_000_000 if soft == resource.RLIM_INFINITY else min(soft,100_000_000)
    resource.setrlimit(resource.RLIMIT_AS,(cap,hard))
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work=Path(temp)
        if base is None:
            base=work/'base'
            subprocess.run([ROOT/'research/warm',corpus,str(budget),base,str(limit)],
                           env={**os.environ,'OMP_STACKSIZE':'256K','MALLOC_ARENA_MAX':'1'},check=True)
        with open(base,'rb') as f:
            size=0
            while True:
                header=f.read(4)
                if len(header)!=4: raise ValueError('counted base vocabulary required')
                width,=struct.unpack('<I',header)
                if not width: break
                if not 2<=width<=limit: raise ValueError('base piece violates length limit')
                f.seek(width,1)
                size+=1
            if f.read(4)!=b'MPF1' or len(f.read())!=8*(size+256):
                raise ValueError('invalid base counts')
        if size>budget: raise ValueError('base exceeds requested vocabulary budget')
        final=work/'result'
        if size<2:
            shutil.copyfile(base,final)
        else:
            side=isqrt(size)
            tool=ROOT/'research/tables'
            subprocess.run([tool,base,corpus,str(side),str(limit),work/'words',work/'factors'],check=True)
            n,k,f=load(work/'factors')
            optimum,mask=solve(n,k,polynomial(f))
            if mask.bit_count()!=k or table_cost(f,mask)!=optimum or optimum>table_cost(f,(1<<k)-1):
                raise ArithmeticError('exact refit verification failed')
            selected=''.join(str(mask>>i&1) for i in range(n))
            subprocess.run([tool,'--apply',base,corpus,work/'words',selected,final],check=True)
        os.replace(final,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus',type=Path)
    parser.add_argument('K',type=int)
    parser.add_argument('output',type=Path)
    parser.add_argument('L',type=int,nargs='?',default=24)
    parser.add_argument('--base',type=Path)
    a=parser.parse_args()
    if a.K<0 or a.L<1: parser.error('K >= 0 and L >= 1 required')
    run(a.corpus,a.K,a.output,a.L,a.base)
