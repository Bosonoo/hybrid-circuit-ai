"""Matching ranks and local verification of conflicting partial answers.

Requires only standard Python. Row order is increasing degree then row
number. Column choices are ascending. The first assignment has rank one.
"""
from functools import cache
from itertools import product


class Ranks:
    def __init__(self,n,edges):
        assert len(set(edges))==len(edges) and 0<n<256
        assert all(0<=a<n and 0<=b<n for a,b in edges)
        self.n=n
        self.edges=edges
        self.allowed=[sorted(y for x,y in edges if x==i) for i in range(n)]
        self.order=sorted(range(n),key=lambda i:(len(self.allowed[i]),i))
        self.ids={p:i for i,p in enumerate(edges)}
        self.full=(1<<n)-1
        @cache
        def count(mask):
            if not mask:
                return 1
            x=self.order[n-mask.bit_count()]
            return sum(count(mask^(1<<y)) for y in self.allowed[x] if mask>>y&1)
        self.count=count
        self.total=count(self.full)

    def unrank(self,k):
        if not 1<=k<=self.total:
            raise ValueError("invalid assignment number")
        mask=self.full
        placed=[]
        for x in self.order:
            for y in self.allowed[x]:
                if mask>>y&1:
                    later=mask^(1<<y)
                    amount=self.count(later)
                    if k<=amount:
                        placed.append(self.ids[x,y])
                        mask=later
                        break
                    k-=amount
            else:
                raise AssertionError("no next column")
        assert not mask and k==1
        return tuple(placed)

    def extend(self,quad):
        # Any extension is sufficient. Avoid enumerating lower ranks.
        requested=[self.edges[i]for i in quad]
        frozen=dict(requested)
        if (len(frozen)!=len(requested) or
                len(set(frozen.values()))!=len(requested)):
            raise ValueError("colliding request")
        extra={}
        blocked=set(frozen.values())
        def add(row,seen):
            for y in self.allowed[row]:
                if y in blocked or y in seen:
                    continue
                seen.add(y)
                if y not in extra or add(extra[y],seen):
                    extra[y]=row
                    return True
            return False
        for x in self.order:
            if x not in frozen and not add(x,set()):
                raise ValueError("no extension")
        chosen=frozen|{x:y for y,x in extra.items()}
        k=1
        mask=self.full
        for x in self.order:
            for y in self.allowed[x]:
                if mask>>y&1:
                    later=mask^(1<<y)
                    if y==chosen[x]:
                        mask=later
                        break
                    k+=self.count(later)
            else:
                raise AssertionError("bad extension")
        assert not mask and set(quad)<=set(self.unrank(k))
        return k


def local(edges,subset,block):
    row,col={},{}
    for i in subset:
        x,y=edges[i]
        assert x not in row and y not in col
        row[x]=col[y]=i
    a,b,c,d=block[:4]
    return row[a],row[b],col[c],col[d]


def signature(quad,test):
    i,j,k,m=quad
    return tuple(int(test(a,b,x==y)) for x,a in enumerate((i,j))
                 for y,b in enumerate((k,m)))


def constraints(quad,hits):
    # Index by donor identity AND role. Empty the complete pattern.
    if all(hits):
        return set()
    arcs=set()
    for flag,(i,j) in zip(hits,product(range(2),repeat=2),strict=True):
        if flag:
            a,b=(0,quad[i]),(1,quad[2+j])
            arcs.add((a,b) if i==j else (b,a))
    return arcs


def conflict(arcs):
    todo=set(arcs)
    while todo:
        outgoing={a for a,b in todo}
        incoming={b for a,b in todo}
        sources=outgoing-incoming
        if not sources:
            return True
        todo={(a,b)for a,b in todo if a not in sources}
    return False


def verify(ranks,block,k1,k2,test):
    if k1==k2:
        raise ValueError("different assignments required")
    x,y=(local(ranks.edges,ranks.unrank(k),block)for k in (k1,k2))
    a,b=signature(x,test),signature(y,test)
    assert 1<sum(a)<4 and 1<sum(b)<4
    p,q=constraints(x,a),constraints(y,b)
    assert not conflict(p) and not conflict(q) and conflict(p|q)
    return x,y,a,b


def checker(raw,rows,cols,targets,strict,swap=False):
    """Read out the two saved answers. Ambiguity code 23 never earns credit."""
    a,b=targets
    assert 0<=a<23 and 0<=b<23 and a!=b
    def test(i,j,diagonal):
        goals=(a,b) if diagonal else (b,a)
        at=115*j+i if swap else 115*i+j
        for h,w in enumerate(goals):
            if raw[h][at]!=w or (strict and (w==rows[h][i] or w==cols[h][j])):
                return False
        return True
    return test
