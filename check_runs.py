"""Compares how long notes are held / rests last in your training data vs. a generated file.
Usage: python check_runs.py <training file_dataset.txt> <generated .txt>"""
import sys
import numpy as np

def stats(path):
    toks = open(path).read().split()
    holds, rests = [], []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t not in ("_", "r", "/"):
            j = i + 1
            while j < len(toks) and toks[j] == "_":
                j += 1
            holds.append(j - i); i = j
        elif t == "r":
            j = i
            while j < len(toks) and toks[j] == "r":
                j += 1
            rests.append(j - i); i = j
        else:
            i += 1
    return toks, np.array(holds), np.array(rests)

for path in sys.argv[1:]:
    toks, h, r = stats(path)
    print(f"\n{path}: {len(toks):,} steps, {100*toks.count('_')/len(toks):.0f}% '_', {100*toks.count('r')/len(toks):.0f}% 'r'")
    for name, a in (("note length (steps)", h), ("rest length (steps)", r)):
        if len(a):
            print(f"  {name}: median {np.median(a):.0f}, p95 {np.percentile(a,95):.0f}, p99 {np.percentile(a,99):.0f}, max {a.max()}  (12 steps = 1 beat)")
