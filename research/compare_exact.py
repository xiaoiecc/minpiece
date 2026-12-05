"""Independent one-worker CP-SAT models, using either input tables or signed terms."""
import argparse
from statistics import median
from time import perf_counter
from ortools.sat.python import cp_model
from exact_exchange import load, polynomial, solve, table_cost


def cpsat(n, k, factors, signed):
    model = cp_model.CpModel()
    x = [model.new_bool_var(f'x{i}') for i in range(n)]
    model.add(sum(x) == k)
    terms = []
    if signed:
        for mask, c in polynomial(factors).items():
            indices = [j for j in range(n) if mask >> j & 1]
            if len(indices) < 2:
                terms.append(c if not indices else c*x[indices[0]])
            else:
                product = model.new_bool_var('')
                model.add_min_equality(product, [x[j] for j in indices])
                terms.append(c * product)
    else:
        for scope, table in factors:
            xs = [x[j] for j in range(n) if scope >> j & 1]
            if len(xs) < 2:
                terms.append(table[0] + ((table[1]-table[0])*xs[0] if xs else 0))
            else:
                index = model.new_int_var(0,len(table)-1,'')
                model.add(index == sum((1<<j)*v for j,v in enumerate(xs)))
                value = model.new_int_var(min(table),max(table),'')
                model.add_element(index, table, value)
                terms.append(value)
    model.minimize(sum(terms))
    engine = cp_model.CpSolver()
    engine.parameters.num_workers = 1
    result = engine.solve(model)
    if result != cp_model.OPTIMAL:
        raise RuntimeError('uncertified answer')
    mask = sum(1<<i for i in range(n) if engine.value(x[i]))
    value = round(engine.objective_value)
    assert value == table_cost(factors,mask)
    return value, mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument('tables')
    p.add_argument('--trials',type=int,default=3)
    args=p.parse_args()
    n,k,f=load(args.tables)
    methods={'factor_dp':lambda:solve(n,k,polynomial(f)),
             'cp_raw':lambda:cpsat(n,k,f,False),
             'cp_signed':lambda:cpsat(n,k,f,True)}
    times={m:[] for m in methods}; reference=None
    for t in range(args.trials):
        order=list(methods)
        for m in order[t%3:]+order[:t%3]:
            start=perf_counter(); value,_=methods[m](); times[m].append(perf_counter()-start)
            if reference is None: reference=value
            assert reference==value
    for m,ts in times.items():
        print(m,reference,median(ts),ts)

if __name__=='__main__': main()
