"""ONEANCHOR. Impose one unchanged score vector at mask zero.

A root-compatible DAG yields explicit topological gaps. For an
independent check and integer realization, run oneanchor_replay.py.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oneanchor_atlas as a
import cubelabel_apply as c


@lru_cache(None)
def atlas():
    return {r["word"]:(tuple((int(i), int(j)) for i, j in json.loads(r["orders"])),
                       bool(json.loads(r["extra"]))) for r in c.rows(a.c.METRICS, "oneanchor_atlas")}


@lru_cache(100000)
def implication(row):
    word, names = a.orient(row)
    if word not in atlas():
        assert a.c.defects(row)
        return None
    graph, extra = atlas()[word]
    return tuple((names[i], names[j]) for i, j in graph), extra


def encode(items):
    return "".join(chr(i+97) for i in items)


def order(edges, root, n):
    """Ranks increase with gaps. A repeated blocked predecessor gives a cycle."""
    blocked = [set() for _ in range(n)]
    for i, j in edges:
        blocked[j].add(i)
    depth = [-1]*n
    depth[root] = 0
    for k in range(1, n):
        todo = [j for j, r in enumerate(depth) if r < 0]
        if not todo:
            break
        free = [j for j in todo if all(depth[x] >= 0 for x in blocked[j])]
        if not free:
            track = []
            j = min(todo)
            while j not in track:
                track.append(j)
                j = min(x for x in blocked[j] if x in todo)
            return False, tuple(reversed(track[track.index(j):]))
        for i in free:
            depth[i] = k
    assert min(depth) == 0 and all(depth[i] < depth[j] for i, j in edges)
    return True, tuple(depth)


def decide(group, n=23):
    root = group[0][0]
    G = {}
    bad = []
    extra = 0
    assert len(group) == n
    for d, row in enumerate(group):
        assert len(row) == 8 and row[0] == root and min(row) >= 0 and max(row) < n
        effects = implication(tuple(row))
        if effects is None:
            bad.append(d)
            continue
        edges, plus = effects
        extra += plus
        for e in edges:
            assert root not in e
            G.setdefault(e, d)
    if bad:
        return ("local", encode(bad), len(G), extra, -1)
    ok, data = order(G, root, n)
    if ok:
        return ("rank" if G else "tied", encode(data), len(G), extra, max(data))
    donors = tuple(G[i, j] for i, j in zip(data, data[1:]+data[:1], strict=True))
    return ("cycle", encode(data)+":"+encode(donors), len(G), extra, -1)


def measure(reverse):
    trials = c.load("twoinks")
    cases = []
    totals = []
    for key in sorted(trials, reverse=reverse):
        _, i, arm, panel = key
        entries = trials[key]
        assert set(entries) == set(range(len(entries)))
        for q, name in enumerate(c.QUESTION):
            labels = Counter()
            for j in sorted(entries, reverse=reverse):
                sent, _, planes, earlier = entries[j]
                rows = planes[23*q:23*(q+1)]
                assert rows[sent] == [earlier[2*q]]*8
                verdict, info, edges, extras, top = decide(rows)
                cases.append(dict(seed=i, arm=arm, panel=panel, question=name, j=j,
                                  verdict=verdict, evidence=info, edges=edges, extra=extras, levels=top))
                labels[verdict] += 1
                labels["extra"] += int(extras > 0)
            assert sum(labels[v] for v in ("tied", "rank", "local", "cycle")) == len(entries)
            totals.append(dict(seed=i, arm=arm, panel=panel, question=name, groups=len(entries),
                               tied=labels["tied"], rank=labels["rank"], cycle=labels["cycle"],
                               local=labels["local"], extra=labels["extra"]))
    def point(x):
        return x["seed"], x["arm"], x["panel"], x["question"], x.get("j", -1)
    assert len(cases) == 15660
    return sorted(cases, key=point), sorted(totals, key=point)


def main():
    begin = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    z = p.parse_args()
    a.c.clock(begin, z.elapsed)
    cases, totals = measure(z.reverse)
    a.table("joint", cases, z.write)
    a.table("summary", totals, z.write)
    print("ONEANCHOR common scores", Counter(r["verdict"] for r in cases),
          "levels", Counter(r["levels"] for r in cases),
          "exceptional cubes", sum(r["extra"] for r in cases))
    a.c.clock(begin, z.elapsed)


if __name__ == "__main__":
    main()
