"""Every hit pattern on a binary pair of choices without replacement.

This finite verification is separate from trained outcomes. It needs no
other project files. Use Python 3.13 with assertions enabled.
"""
from collections import Counter
from itertools import permutations, product
import sys

# Vertices 0,1 are row 0's two choices. Row 1 has choices 2,3.
# Column 0 has choices 4,5 and column 1 has choices 6,7.
V = range(8)
ALL = (1<<16)-1
CORNERS = list(product(range(2),repeat=4))
ARC = []
for r,c,x,y in CORNERS:
    a=2*r+x
    b=4+2*c+y
    ARC.append((a,b) if r==c else (b,a))
assert len(set(ARC))==16
MATCHES = [sum(1<<i for i,(r,c,x,y) in enumerate(CORNERS)
               if x==(r^s) and y==(c^t))
           for s,t in product(range(2),repeat=2)]
assert sum(MATCHES)==ALL and all(m.bit_count()==4 for m in MATCHES)


def by_orders(reverse):
    """Start with every forward edge set. Close under deletion at cost zero.

    Then add arbitrary further hits at cost one. This minimizes the number
    of backward hits over the 8! possible orders.
    """
    table=bytearray([17])*(1<<16)
    for order in permutations(reversed(V) if reverse else V):
        mask=sum(1<<i for i,(x,y) in enumerate(ARC) if order[x]<order[y])
        table[mask]=0
    for mask in range(ALL,-1,-1):
        if table[mask]==0:
            bits=mask
            while bits:
                b=bits&-bits
                table[mask^b]=0
                bits^=b
    for mask in range(ALL+1):
        val=table[mask]+1
        left=mask^ALL
        while left:
            b=left&-left
            if table[mask|b]>val:
                table[mask|b]=val
            left^=b
    return table


def by_cycles(reverse):
    """Any cycle must lose an edge. Recurse on one explicit cycle."""
    out=[[(i,y)for i,(x,y) in enumerate(ARC)if x==u] for u in V]
    if reverse:
        out=[line[::-1] for line in out]
    table=bytearray(1<<16)
    for mask in range(1<<16):
        # Produce an actual cycle, if any, by extending simple paths.
        done=set()
        def seek(x,path,seen):
            if x in seen:
                return path[seen.index(x):]
            if x not in done:
                for i,y in out[x]:
                    if mask>>i&1:
                        ans=seek(y,path+[i],seen+[x])
                        if ans:
                            return ans
                done.add(x)
            return []
        for v in V:
            cycle=seek(v,[],[])
            if cycle:
                table[mask]=min(table[mask^(1<<i)] for i in cycle)+1
                break
    return table


def key(mask, costs):
    hits=mask.bit_count()
    local=sum(block&mask==block for block in MATCHES)
    shared=costs[mask]
    assert 0<=local<=shared<=hits//4
    assert hits<=12+local and 4*(shared-local)<=3*(4-local)
    return hits,local,shared,shared-local


def check(reverse=False):
    costs=by_orders(reverse)
    assert costs==by_cycles(reverse)
    counts=Counter()
    best=[]
    equality=[]
    for mask in range(ALL+1):
        h,l,s,g=key(mask,costs)
        counts[g]+=1
        if 4*g==3*(4-l):
            equality.append(mask)
        if g==3:
            best.append(mask)
            assert (h,l,s)==(12,0,3)
    predicted=[ALL^sum(1<<j for j,(_,_,x,y)in enumerate(CORNERS)
                       if (x,y)==pair) for pair in product(range(2),repeat=2)]
    assert sorted(predicted)==best and len(best)==4
    assert equality==best+[ALL]
    print("Boundary including full",equality)
    print("Gap counts", sorted(counts.items()))
    print("Maximizers", best)
    print("Checked",len(costs),"patterns and",40320,"orders")
    return counts, best


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions")
    if sys.argv[1:] not in ([],["--reverse"]):
        raise ValueError("only --reverse")
    check(bool(sys.argv[1:]))
