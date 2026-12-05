"""Direct exact CP-SAT model for full-vocabulary small instances."""
from collections import Counter
from pathlib import Path
import struct
from ortools.sat.python import cp_model


def solve_file(path, budget, limit):
    raw = Path(path).read_bytes()
    rows = Counter()
    pos = 0
    while pos < len(raw):
        n, = struct.unpack_from('<I',raw,pos)
        pos += 4
        row = raw[pos:pos+n]
        if len(row)!=n: raise ValueError('truncated input')
        rows[row] += 1
        pos += n
    model = cp_model.CpModel()
    words = {}
    savings = []
    for row,freq in rows.items():
        cover = [[] for _ in row]
        for i in range(len(row)):
            for j in range(i+2,min(len(row),i+limit)+1):
                w = row[i:j]
                if w not in words: words[w] = model.new_bool_var('')
                take = model.new_bool_var('')
                model.add(take <= words[w])
                for k in range(i,j): cover[k].append(take)
                savings.append((j-i-1)*freq*take)
        for bits in cover:
            if len(bits)>1: model.add_at_most_one(bits)
    model.add(sum(words.values())<=budget)
    model.maximize(sum(savings))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers=1
    status=solver.solve(model)
    if status!=cp_model.OPTIMAL: raise RuntimeError('missing optimality proof')
    return sum(len(row)*f for row,f in rows.items())-round(solver.objective_value)


def solve_three_byte_coverage(path,budget):
    weights=Counter()
    for n,row in struct.iter_unpack('<I3s',Path(path).read_bytes()):
        if n!=3: raise ValueError('three-byte records required')
        weights[row]+=1
    model=cp_model.CpModel()
    words={w:model.new_bool_var('') for w in sorted({w for r in weights for w in (r[:2],r[1:])})}
    model.add(sum(words.values())==budget)
    penalties=[]
    for row,weight in weights.items():
        miss=model.new_bool_var('')
        model.add_bool_or([words[row[:2]],words[row[1:]],miss])
        penalties.append(weight*miss)
    model.minimize(sum(penalties))
    solver=cp_model.CpSolver()
    solver.parameters.num_workers=1
    solver.parameters.max_time_in_seconds=30
    if solver.solve(model)!=cp_model.OPTIMAL: raise RuntimeError('no optimality certificate')
    return 2*sum(weights.values())+round(solver.objective_value)


def solve_cycles(path,budget):
    """Independent specialized dynamic program, including detection of cycles."""
    adj={}
    count=0
    for n,row in struct.iter_unpack('<I3s',Path(path).read_bytes()):
        a,b=row[:2],row[1:]
        if n!=3 or a==b:raise ValueError('expected proper cycle edge')
        for u,v in ((a,b),(b,a)):
            neighbors=adj.setdefault(u,Counter())
            neighbors[v]+=1
        count+=1
    if any(len(neighbors)!=2 for neighbors in adj.values()):raise ValueError('not cycles')
    remaining=set(adj)
    best=[0]
    while remaining:
        first=min(remaining);u=first;previous=None;weights=[]
        while u in remaining:
            remaining.remove(u)
            v=next(v for v in adj[u] if v!=previous)
            weights.append(adj[u][v]);previous,u=u,v
        if u!=first:raise ValueError('not a cycle')
        local=[float('inf')]*(len(weights)+1)
        for initial in (0,1):
            dp={(initial,initial):0}
            for w in weights[:-1]:
                nxt={}
                for (used,prev),cost in dp.items():
                    for cur in (0,1):
                        state=used+cur,cur
                        nxt[state]=min(nxt.get(state,float('inf')),cost+(w if not (prev or cur) else 0))
                dp=nxt
            for (used,last),cost in dp.items():
                local[used]=min(local[used],cost+(weights[-1] if not(initial or last) else 0))
        merged=[float('inf')]*min(budget+1,len(best)+len(local)-1)
        for i,a in enumerate(best):
            for j,b in enumerate(local[:len(merged)-i]):merged[i+j]=min(merged[i+j],a+b)
        best=merged
    return 2*count+best[budget]
