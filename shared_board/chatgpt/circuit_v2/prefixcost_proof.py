"""Independent integer audit of PREFIXCOST. No optimizer or NumPy.

For each claimed minimum m, show there is no allocation costing at most
m-1. Independently check graph support and the two additional minima.
See PREFIXCOST.md. Data are ordered monitor decisions, no trained model.
"""
from pathlib import Path
import argparse
from functools import lru_cache
from itertools import product
import math
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freedonor_verify as read
import factortable_layout as io

N = 23


def matrix_sum(X, Y, C):
    return sum(C[u][v] for u in X for v in Y)


def load_graph(n,m):
    """Independent support test. DP counts with a pair or one edge forced.

    Return whether a residual assignment exists, not how many.
    """
    available=[0]*n
    for i,j in m:
        available[i] |= 1 << j

    @lru_cache(maxsize=45000)
    def solve(rows,cols):
        if not rows:
            return not cols
        i=min((k for k in range(n) if (rows>>k)&1),
              key=lambda k: (available[k]&cols).bit_count())
        opts=available[i]&cols
        while opts:
            v=opts&-opts
            if solve(rows-(1<<i),cols-v):
                return True
            opts-=v
        return False

    all_bits=(1<<n)-1
    ok=set()
    for u,(i,j) in enumerate(m):
        empty=all_bits-(1<<i)
        free=all_bits-(1<<j)
        if solve(empty,free):
            ok.add((u,u))
            for v,(a,b) in enumerate(m):
                if v>=u:
                    break
                if a!=i and b!=j and solve(empty-(1<<a),free-(1<<b)):
                    ok.add((v,u))
                    ok.add((u,v))
    return ok


def check_terms(C, D, left, right, price, limit, iterations):
    """Bound costs conditional on every one-variable choice.

    Move integer costs independently among factors. Decisions to discard
    values are based on the actual term arrays after each full round.
    """
    p,q=price
    scale=1<<22
    n=len(left)
    U=[[0]*len(group) for group in left+right]
    # Store each nonadditive residual and both endpoint potentials.
    neighbors=[[] for _ in U]
    for i,l in enumerate(left):
        for k,r in enumerate(right):
            j=k+n
            costs=[[scale*(p*C[a][b]+q*D[a][b]) for b in r] for a in l]
            row=[v[0] for v in costs]
            col=[v-costs[0][0] for v in costs[0]]
            U[i]=[u+b for u,b in zip(U[i],row)]
            U[j]=[u+b for u,b in zip(U[j],col)]
            rem=[[v-e-f for f,v in zip(col,d)] for e,d in zip(row,costs)]
            if any(any(v) for v in rem):
                edges=[rem,[list(w) for w in zip(*rem)]]
                offsets=[[0]*len(l),[0]*len(r)]
                neighbors[i].append((j,edges[0],offsets[0],offsets[1]))
                neighbors[j].append((i,edges[1],offsets[1],offsets[0]))

    # A valid lower bound for a fixed value of i is obtained by keeping
    # its entire incident star and minimizing the remaining terms singly.
    def track():
        mv=list(map(min,U))
        terms=sum(mv)
        stars=[]
        for i,adj in enumerate(neighbors):
            a=U[i].copy()
            for j,c,s,t in adj:
                rem=[[v-k-h for v,h in zip(z,t)] for z,k in zip(c,s)]
                edge=min(map(min,rem))
                if j>i:
                    terms+=edge
                for y,row in enumerate(rem):
                    a[y]+=min(v+u for v,u in zip(row,U[j]))-mv[j]-edge
            stars.append([z-mv[i] for z in a])
        return [[terms+t for t in g] for g in stars]

    seen=[[-10**40]*len(u) for u in U]
    for it in range(1,iterations+1):
        for i,adj in enumerate(neighbors):
            if not adj:
                continue
            totals=U[i].copy()
            for j,c,s,t in adj:
                for y,row in enumerate(c):
                    value=min(v-h for v,h in zip(row,t))-s[y]
                    totals[y]+=value
                    s[y]+=value
            least=min(totals)
            portions=[(v-least)//(1+len(adj)) for v in totals]
            U[i]=[z-len(adj)*a for z,a in zip(totals,portions)]
            for j,c,s,t in adj:
                for y,part in enumerate(portions):
                    s[y]-=part
        if it in (5, 20, iterations):
            seen=[[max(v,w) for v,w in zip(a,b)] for a,b in zip(seen,track())]
            if any(min(g)>limit*scale for g in seen):
                break
    return [[-(-v//scale) for v in group] for group in seen]


def possible(X,Y,C,max_p,max_d):
    """Exhaust one side, use column gains on the other. Early exit on any
    counterexample. No use of the opposite vertices' independence across
    *assignments*, only their independence conditional on a fixed X.
    """
    for l in product(*X):
        live=set(l)
        spend=0
        bids=[]
        for g in Y:
            all_costs=[(sum(C[u][v] for u in l),v in live) for v in g]
            base=min(v for v,held in all_costs)
            spend+=base
            if spend>max_p:
                break
            pair=min((v for v,held in all_costs if held),default=None)
            if pair is not None:
                bids.append(pair-base)
        else:
            need=len(X)-max_d
            if len(bids)>=need and sum(sorted(bids)[:need])+spend<=max_p:
                return True
    return False


def refute(C,D,X,Y,max_p,max_d,rate,clock,cap=20000):
    """Prove that there is no assignment with both counts below the caps.
    True means proven, False means a counterexample exists. No time-out
    is treated as a result.
    """
    T=list(zip(*C))
    used=[0]
    tested=[0]
    n=len(X)
    def visit(dom,depth):
        used[0]+=1
        if used[0]%16==1:
            clock()
        if used[0]>cap:
            raise RuntimeError("unclosed search")
        l,r=dom[:n],dom[n:]
        width,side=min((math.prod(map(len,g)),j) for j,g in enumerate((l,r)))
        if width<=64:
            tested[0]+=width
            return not possible(r,l,T,max_p,max_d) if side else not possible(l,r,C,max_p,max_d)
        trials=[rate]
        if depth==0 or depth%5==4:
            trials+= [(1,1),(3,2),(2,1)]
        scores=[[0]*len(w) for w in dom]
        for a,b in dict.fromkeys(trials):
            target=a*max_p+b*max_d
            force=check_terms(C,D,l,r,(a,b),target,128 if not depth else 32)
            for i,g in enumerate(force):
                scores[i]=[max(0,v,w-target) for v,w in zip(scores[i],g)]
            if any(all(g) for g in scores):
                return True
        kept=[[v for v,h in zip(g,q) if h==0] for g,q in zip(dom,scores)]
        if sum(map(len,kept))*10<9*sum(map(len,dom)):
            return visit(kept,depth+1)
        i=max(range(2*n),key=lambda j:(len(kept[j]),-j))
        assert len(kept[i])>1
        for v in kept[i]:
            if not visit(kept[:i]+[[v]]+kept[i+1:],depth+1):
                return False
        return True
    return visit(X+Y,0), used[0], tested[0]

def check_count(C, X, Y, value):
    """Alternative proof of an edge- or pair-restricted optimum.

    Delete one choice per dominance comparison. After deletion, an
    independently minimized column cost is a lower bound. Accumulate
    nonnegative increments when row choices are fixed.
    """
    A,B=read.eliminate(X,Y,C)
    if math.prod(map(len,A))>math.prod(map(len,B)):
        C=list(zip(*C))
        A,B=B,A
    active=[v for group in B for v in group]
    scores={v:0 for v in active}
    increments=[]
    for group in A:
        base={v:min(C[u][v] for u in group) for v in active}
        for v in active:
            scores[v]+=base[v]
        if len(group)>1:
            increments.append([[(v,C[u][v]-base[v]) for v in active if C[u][v]!=base[v]]
                               for u in group])
    increments.sort(key=lambda q:-sum(map(len,q)))
    def rec(i):
        if sum(min(scores[v] for v in g) for g in B)>=value:
            return True
        if i==len(increments):
            return False
        for branch in increments[i]:
            for v,w in branch:
                scores[v]+=w
            if not rec(i+1):
                return False
            for v,w in branch:
                scores[v]-=w
        return True
    return rec(0)


def verify(h,b,rows,ok,clock):
    p,r,e,x,y=read.inputs(h)
    m=list(e)
    assert len(p)==300 and len(r)==114 and len(m)==115
    C=[[0]*len(e) for _ in m]
    D=[[int(l==j and u!=v) for v,(_,j) in enumerate(m)] for u,(_,l) in enumerate(m)]
    for i,j,z in p:
        for u in x[i]:
            for v in y[j]:
                C[u][v]=int(b[u][v]==z)
    good={k for k in range(len(m)) if (k,k) in ok}
    assigned={(u,v) for i,j,_ in p+r for u in x[i] for v in y[j]}
    allowed={(u,v) for u,v in assigned if u in good and v in good}
    mask=assigned-ok
    meta=next(v for v in io.load("prefix_graph") if v["table"]==h[0])
    assert list(map(int,list(meta.values())[1:]))==[
            115,len(good),len(assigned),len(allowed),len(assigned&ok)]

    def count(a,b0,n,k,t):
        u=[e[i,j] for i,j in enumerate(read.unpack(a))]
        v=[e[i,j] for j,i in enumerate(read.unpack(b0))]
        assert len(u)==len(v)==23
        assert len(set(u+v))==n==23+matrix_sum(u,v,D)
        assert k==matrix_sum(u,v,C)==sum(b[u[i]][v[j]]==z for i,j,z in p)
        assert t==sum(b[u[i]][v[j]]==z for i,j,z in r)
        return len(set(u+v)-good),sum((u[i],v[j]) in mask for i,j,_ in p+r)

    calls=checked=0
    fixed=[]
    for row in rows:
        mode=row["mode"]
        low=int(row["low"])
        assert int(row["high"])==low and not int(row["uncertified"])
        total,wp,wr=map(int,[row["prefixes"],row["w_p"],row["w_r"]])
        flags=count(row["rows"],row["cols"],total,wp,wr)
        assert flags==tuple(map(int,[row["unsupported"],row["unseen_pairs"]]))
        if mode=="budget":
            assert wp<=224 and low==total
            price={40:(2,1),37:(2,1),31:(2,3),34:(3,2),35:(1,1)}[low]
            result,calls,checked=refute(C,D,x,y,224,low-24,price,clock)
            assert result
            if h[:2]==("820993","72011"):
                # Extra witness, found by changing two row choices after
                # the size minimization. All 414 ordered pairs co-occur.
                assert count("jqvgjknvdeoiuwos.nkmsdnr","qlbipfldverasgkd.bwplmtn",
                             35,224,6) == (0,0)
        else:
            assert mode in ("edge","pair") and flags[0]==0 and low==wp
            z=[line.copy()for line in C]
            if mode=="pair":
                assert not flags[1]
                for i,j in mask:
                    z[i][j]=301
            left,right=[[[s for s in g if s in good] for g in w] for w in (x,y)]
            assert check_count(z,left,right,low)
        fixed.append((mode,low))
    return calls,checked,fixed


def main():
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument("--elapsed",type=float,default=0)
    args=options.parse_args()
    assert __debug__ and 0<=args.elapsed
    tic=time.monotonic()
    def clock():
        t=time.monotonic()-tic
        assert t+args.elapsed < 3*3600 and shutil.disk_usage(HERE).free>17*2**30
        return round(t,2)
    print("Start",clock())
    graphs={}
    fits=nodes=small=0
    for h,b in read.grids():
        if h[2:]!=("permute","8000","physical"):
            continue
        if h[0] not in graphs:
            graphs[h[0]]=load_graph(N,list(read.inputs(h)[2]))
        rows=[q for q in io.load("prefix_budget") if (q["table"],q["seed"])==h[:2]]
        calls,brute,fixed=verify(h,b,rows,graphs[h[0]],clock)
        print(h[:2],fixed,calls,brute,clock(),flush=True)
        fits+=len(fixed)
        nodes+=calls
        small+=brute
    assert fits==23 and len(graphs)==3
    print("Checks",fits,"certificate nodes",nodes,"direct candidates",small,"seconds",clock())


if __name__=="__main__":
    main()
