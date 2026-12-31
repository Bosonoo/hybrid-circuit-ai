"""SAMEORDER. Project all perfect matchings to local source pairs two ways."""
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import transversal_cover as full


def demands(edges, corners):
    out = {}
    for cell in corners:
        row,col = cell
        assert cell not in edges and cell not in out
        out[cell] = [(i,j) for i,(a,_) in enumerate(edges) if a==row
                      for j,(_,b) in enumerate(edges) if b==col]
    pairs = [p for group in out.values() for p in group]
    assert len(pairs)==len(set(pairs))
    return out


def minor(n, edges, pinned, wants, reverse):
    """Fix one edge. Prefix and suffix counts give every second-edge count."""
    coords = [(j,i) for i,j in edges] if reverse else edges
    r,c = coords[pinned]
    lines = [[(1<<j,d) for d,(a,j) in enumerate(coords) if a==i and j!=c]
             for i in range(n) if i!=r]
    lines.sort(key=lambda entries:(len(entries),-sum(x for x,_ in entries)))
    mask = ((1<<n)-1)^(1<<c)

    @cache
    def suffix(remaining):
        if not remaining:
            return 1
        count = 0
        for bit,_ in lines[n-1-remaining.bit_count()]:
            if bit & remaining:
                count += suffix(remaining^bit)
        return count

    totals = Counter()
    ways = suffix(mask)
    if ways:
        # The prefix can be empty for partial choices with no extension.
        before = {mask:1}
        for line in lines:
            after = defaultdict(int)
            for remain,num in before.items():
                for bit,e in line:
                    if bit & remain:
                        ahead = remain^bit
                        count = suffix(ahead)
                        if count:
                            after[ahead] += num
                            if e in wants:
                                totals[e] += count*num
            before = after
        assert before=={0:ways}
    suffix.cache_clear()
    return {d:totals[d] for d in wants}


def census(n, edges, corners, reverse=False, tick=lambda:None):
    if not (len(edges)==len(set(edges)) and corners):
        raise ValueError("geometry")
    pairs = demands(edges,corners)
    wanted = defaultdict(set)
    weights = {}
    for items in pairs.values():
        for i,j in items:
            assert i!=j
            weights[i,j]=0
            a,b = (j,i) if reverse else (i,j)
            wanted[a].add(b)
    total = 0
    for count,bits in full.blocks(n,edges,reverse=reverse,cap=2**(16 if reverse else 18)):
        tick()
        total += count
        for i,j in weights:
            weights[i,j] += (bits[i] & bits[j]).bit_count()
    other = {}
    for i in sorted(wanted,reverse=reverse):
        tick()
        for j,value in minor(n,edges,i,wanted[i],reverse).items():
            other[(j,i) if reverse else (i,j)]=value
    assert total>0 and weights==other
    assert all(sum(weights[p] for p in cells)==total for cells in pairs.values())
    return total,weights
