"""Check a bipartite order by upper-bounding independent prefix gains.

A separate traversal uses neither greedy insertion witnesses nor sorted
compatible runs. Comparisons operate on exact nonnegative integer lanes.
"""
from collections import defaultdict


def problem(n,arcs):
    # Independently trim directed edges that cannot affect the minimum.
    links=set(arcs)
    while True:
        active=set(a for a,b in links)&set(b for a,b in links)
        inner={(i,j)for i,j in links if i in active and j in active}
        if inner==links:
            break
        links=inner
    adjacent={i:set() for i in active}
    for x,y in links:
        adjacent[x].add(y)
        adjacent[y].add(x)
    a,b=set(),set()
    while active:
        x=max(active)
        layer={x}
        color=0
        parts=[set(),set()]
        while layer:
            parts[color].update(layer)
            active-=layer
            nxt={y for z in layer for y in adjacent[z]}
            assert not nxt & parts[color]
            layer=active & nxt
            color^=1
        small,big=sorted(parts,key=len)
        a.update(small)
        b.update(big)
    i,j=sorted(a),sorted(b)
    assert all((x in a and y in b)or(x in b and y in a)for x,y in links)
    return i,j


class Codes:
    """The high bit of each digit protects against borrowing."""
    def __init__(self,m,bound):
        assert m>0 and bound>0
        self.width=bound.bit_length()+1
        self.count=m
        self.flag=1<<(self.width-1)
        self.reduce=2*self.flag-1
        self.guards=sum(self.flag<<(i*self.width)for i in range(m))

    def pack(self,a):
        assert len(a)==self.count and min(a)>=0 and max(a)<self.flag
        return sum(x<<(i*self.width) for i,x in enumerate(a))

    def at_least(self,x,y):
        return ((x|self.guards)-y)&self.guards==self.guards

    def envelope(self,x,y):
        bits=((x|self.guards)-y)&self.guards
        take=bits-(bits>>(self.width-1))
        return y^((x^y)&take)

    def total(self,z):
        # The sum of all digits is below the radix minus one.
        return z%self.reduce


def prove(n,arcs,answer,permutation,tick=lambda:None):
    if len(permutation)!=n or set(permutation)!=set(range(n)):
        raise ValueError("bad witness")
    for (i,j),w in arcs.items():
        assert 0<=i<n and 0<=j<n and i!=j and type(w)==int and w>0
    if type(answer)!=int or answer!=sum(w for (x,y),w in arcs.items()
                            if permutation.index(y)<permutation.index(x)):
        raise ValueError("price mismatch")
    if answer==0:
        return 0
    a,b=problem(n,arcs)
    if not a:
        raise ArithmeticError("acyclic optimum must be zero")
    # Solve the transposed, reversed order. Each row quantifies how much
    # a vertex can earn by crossing it. Different rows may have both arcs.
    m=len(a)
    unit=sum(arcs.values())
    start=[unit]*len(b)
    op=Codes(len(b),2*unit*len(b)+1)
    value=op.pack(start)
    delta=[]; potential=[]
    baseline=0
    for i in a:
        w=[arcs.get((y,i),0) for y in b]
        loss=[arcs.get((i,y),0) for y in b]
        inc=[x-z for x,z in zip(w,loss)]
        delta.append(op.pack(w)-op.pack(loss))
        potential.append(op.pack([max(0,x) for x in inc]))
        baseline+=sum(w)
    # Contributions of ordered rows sum to a signed difference.
    # Even the full negative part cannot exceed the offset in any digit.
    target=baseline-answer+unit*len(b)
    remaining=(1<<m)-1
    front=defaultdict(list)
    examined=0
    def verify(todo,current,peak,hope):
        nonlocal examined
        examined+=1
        if examined&16383==0:
            tick()
        if op.total(op.envelope(peak,current+hope))<=target:
            return True
        if not todo:
            return False
        candidates=front[todo]
        if any(op.at_least(better,peak) for better in candidates):
            return True
        menu=todo
        while menu:
            bit=menu&-menu
            i=bit.bit_length()-1
            menu^=bit
            now=current+delta[i]
            if not verify(todo^bit,now,op.envelope(peak,now),hope-potential[i]):
                return False
        if len(candidates)<80:
            front[todo]=[z for z in candidates if not op.at_least(peak,z)]+[peak]
        return True
    if not verify(remaining,value,value,sum(potential)):
        raise ArithmeticError("strictly better order exists")
    return examined
