"""Exact cardinality-constrained vocabulary search on Minpiece token-count factors."""
import argparse
from collections import Counter
from pathlib import Path


def load(path):
    with open(path) as data:
        variables, budget = map(int, next(data).split())
        factors = []
        for line in data:
            tag, *entries = line.split()
            scope = sum(1 << int(i) for i in tag.split(',')) if tag != '-' else 0
            table = list(map(int,entries))
            if len(table) != 1 << scope.bit_count() or scope >= 1 << variables:
                raise ValueError('invalid factor scope or table')
            factors.append((scope, table))
    return variables, budget, factors


def local_masks(scope):
    masks = [0]
    while scope:
        bit = scope & -scope
        masks += [m | bit for m in masks]
        scope ^= bit
    return masks


def polynomial(factors):
    coefficients = Counter()
    for scope, table in factors:
        values = table.copy()
        step = 1
        while step < len(values):
            for base in range(0, len(values), 2 * step):
                for i in range(base + step, base + 2 * step):
                    values[i] -= values[i-step]
            step *= 2
        for mask, value in zip(local_masks(scope), values):
            if value:
                coefficients[mask] += value
    return {m: c for m, c in coefficients.items() if c}


def merge(left, right, budget):
    size = min(budget+1, len(left)+len(right)-1)
    merged = [None] * size
    for used, (cost, mask) in enumerate(left):
        for extra in range(min(len(right), size-used)):
            value, add = right[extra]
            proposal = cost + value, mask | add
            if merged[used+extra] is None or proposal < merged[used+extra]:
                merged[used+extra] = proposal
    return merged


def dense_frontier(group, coefficients, budget):
    masks = local_masks(group)
    values = [coefficients.get(m, 0) for m in masks]
    step = 1
    while step < len(values):
        for base in range(0, len(values), 2 * step):
            for i in range(base + step, base + 2 * step):
                values[i] += values[i-step]
        step *= 2
    options = [None] * (min(group.bit_count(),budget) + 1)
    for mask, cost in zip(masks, values):
        k = mask.bit_count()
        if k < len(options) and (options[k] is None or cost < options[k][0]):
            options[k] = cost, mask
    return options


def partition(group, edges):
    parts = []
    while group:
        bit = group & -group
        group ^= bit
        parts.append(bit)
    for edge in edges:
        if edge.bit_count() < 2:
            continue
        union = 0
        remaining = []
        for part in parts:
            if part & edge:
                union |= part
            else:
                remaining.append(part)
        parts = remaining + [union]
    return parts


def frontier(group, coefficients, budget):
    if not group or budget == 0:
        return [(coefficients.get(0,0),0)]
    parts = partition(group,coefficients)
    if len(parts) > 1:
        best = [(coefficients.get(0,0),0)]
        for part in parts:
            terms = {m:c for m,c in coefficients.items() if m & part}
            best = merge(best,frontier(part,terms,budget),budget)
        return best
    if group.bit_count() <= 8:
        return dense_frontier(group,coefficients,budget)
    # Fix one switch across the cut. Prefer a separator that reduces the
    # largest remaining component, even when the variable is set to one.
    best_split = None
    remaining = group
    while remaining:
        bit = remaining & -remaining
        remaining ^= bit
        parts = partition(group ^ bit,(m & ~bit for m in coefficients))
        score = max(p.bit_count() for p in parts), -sum(bool(m&bit) for m in coefficients), bit
        if best_split is None or score < best_split:
            best_split = score
    largest, _, bit = best_split
    if largest == group.bit_count()-1:
        if group.bit_count() > 20:
            raise ValueError('component exceeds 20 switches and has no one-switch separator')
    off = {m:c for m,c in coefficients.items() if not m & bit}
    on = Counter(off)
    for m,c in coefficients.items():
        if m & bit:
            on[m ^ bit] += c
    on = {m:c for m,c in on.items() if c}
    no = frontier(group ^ bit,off,budget)
    yes = frontier(group ^ bit,on,budget-1)
    result = list(no)
    for i,(cost,mask) in enumerate(yes,1):
        proposed = cost,mask|bit
        if i == len(result): result.append(proposed)
        else: result[i] = min(result[i],proposed)
    return result


def solve(variables, budget, coefficients):
    return frontier((1<<variables)-1,coefficients,budget)[budget]


def table_cost(factors, selection):
    total = 0
    for scope, table in factors:
        index = 0
        bit = 1
        while scope:
            low = scope & -scope
            if selection & low:
                index |= bit
            scope ^= low
            bit <<= 1
        total += table[index]
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('factors', type=Path)
    args = parser.parse_args()
    variables, budget, factors = load(args.factors)
    coeff = polynomial(factors)
    value, mask = solve(variables, budget, coeff)
    assert mask.bit_count() == budget and table_cost(factors, mask) == value
    print(value, mask)


if __name__ == '__main__':
    main()
