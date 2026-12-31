"""Exact bipartite order search via insertion profiles.

All arc weights are positive integers. Remove sources or sinks. Order only
one vertex class of the remaining bipartite graph. Every vertex in the
other class can choose its own insertion gap in that order.
"""


def price(order, arcs):
    index={x:i for i,x in enumerate(order)}
    return sum(w for (x,y),w in arcs.items() if index[x]>index[y])


def split(n,arcs):
    incoming=[set() for _ in range(n)]
    outgoing=[set() for _ in range(n)]
    for (x,y),weight in arcs.items():
        assert x!=y and 0<=x<n and 0<=y<n and type(weight)==int and weight>0
        outgoing[x].add(y)
        incoming[y].add(x)
    nodes=set(range(n))
    first,last=[],[]
    while True:
        changed=False
        for x in sorted(nodes):
            if not incoming[x].intersection(nodes):
                first.append(x)
            elif not outgoing[x].intersection(nodes):
                last.append(x)
            else:
                continue
            nodes.remove(x)
            changed=True
        if not changed:
            break
    color={}
    for x in sorted(nodes):
        if x in color:
            continue
        color[x]=0
        todo=[x]
        while todo:
            a=todo.pop()
            for b in sorted((incoming[a]|outgoing[a]) & nodes):
                if b in color:
                    assert color[b]!=color[a]
                else:
                    color[b]=1-color[a]
                    todo.append(b)
    return first,last,[x for x in sorted(nodes) if not color[x]],[x for x in sorted(nodes) if color[x]]


def optimize(n,arcs,tick=lambda:None,alternate=False):
    first,last,left,right=split(n,arcs)
    if (len(left)>len(right))!=alternate:
        left,right=right,left
    if not left:
        return 0,tuple(first+last[::-1]),0
    # For each free vertex j and prefix S the cost of putting j in this
    # gap is cost(j,S) = sum(out to S) + sum(in from remaining).
    # Given just S, the first term lower-bounds all future gap costs.
    # All vertices of the free class choose gaps independently.
    weights=lambda i,j:arcs.get((i,j),0)
    left.sort(key=lambda x: -sum(weights(x,y)+weights(y,x) for y in right))
    right.sort(key=lambda x:-sum(weights(x,y)+weights(y,x) for y in left))
    m=len(left)
    gain=[tuple(weights(x,y) for y in right) for x in left]
    pay=[tuple(weights(y,x) for y in right) for x in left]
    base=tuple(map(sum,zip(*gain)))
    zero=(0,)*len(right)
    diffs=[tuple(p-g for p,g in zip(cost,reward))for cost,reward in zip(pay,gain)]
    def realize(perm):
        spots=[[]for _ in range(m+1)]
        value=0
        for j,y in enumerate(right):
            low=now=base[j]
            where=0
            for i,x in enumerate(perm):
                now+=diffs[x][j]
                if low>now:
                    low,where=now,i+1
            spots[where].append(y)
            value+=low
        order=first[:]
        for i,x in enumerate(perm):
            order.extend(spots[i])
            order.append(left[x])
        order.extend(spots[-1])
        order.extend(last[::-1])
        assert len(order)==len(set(order))==n and value==price(order,arcs)
        return value,tuple(order)
    starts=[list(range(m))]
    for negate in (1,-1):
        rank=sorted(range(m),key=lambda i:negate*(sum(pay[i])-sum(gain[i])))
        starts.append(rank)
        for v in right[:3]:
            starts.append(sorted(rank,key=lambda i:negate*(weights(v,left[i])-weights(left[i],v))))
    best,order=min(realize(p) for p in starts)
    def compatible(i,j):
        return not any(x*y<0 for x,y in zip(diffs[i],diffs[j]))
    # Removing a gap between two mutually compatible vertices cannot
    # hurt an insertion. Adjacent compatible vertices may be sorted.
    earlier=[sum(1<<j for j in range(i) if compatible(i,j))for i in range(m)]
    counts=0
    prev={}
    memo={}
    def totals(remaining):
        if remaining not in memo:
            a=remaining&-remaining
            i=a.bit_length()-1
            pg,pc=totals(remaining^a)
            memo[remaining]=(tuple(x+y for x,y in zip(pg,gain[i])),
                             tuple(x-y for x,y in zip(pc,pay[i])))
        return memo[remaining]
    memo[0]=(zero,tuple(map(sum,zip(*pay))))
    def dfs(todo,bounds,seq,forbid):
        nonlocal counts,best,order
        counts+=1
        if (counts&4095)==0:
            tick()
        needs,spent=totals(todo)
        known=tuple(min(a,b+c) for a,b,c in zip(bounds,needs,spent))
        floor=sum(map(min,known,spent))
        if floor>=best:
            return
        if not todo:
            best,order=realize(seq)
            assert best==floor
            return
        key=todo,forbid&todo
        here=prev.get(key,[])
        if any(all(x<=y for x,y in zip(z,known))for z in here):
            return
        if len(here)<64:
            prev[key]=[z for z in here if any(x>y for x,y in zip(known,z))]+[known]
        opts=todo&~forbid
        while opts:
            b=opts&-opts
            i=b.bit_length()-1
            opts^=b
            dfs(todo^b,known,seq+(i,),earlier[i])
    dfs((1<<m)-1,base,(),0)
    return best,order,counts


def solve(n,arcs,tick=lambda:None):
    best,order,_=optimize(n,arcs,tick)
    return best,order
