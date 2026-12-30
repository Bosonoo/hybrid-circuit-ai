"""PREFIXCOST: bounds for minimizing distinct prefixes at fixed accuracy.

Variables are source edges incident to each row or column. An edge selected
at both ends saves a prefix. See PREFIXCOST.md for quantifiers.
"""
import hashlib
import itertools
import math
import numpy as np
import freedonor_core as opt

UNIT = 1 << 23


def edges_charged(columns):
    """One charged pair per row whose chosen edge is not used at both ends."""
    ids = np.asarray(columns)
    n = len(ids)
    return ((ids[:, None] == ids[None, :]) & ~np.eye(n, dtype=bool)).astype('i')


def finish(p, x, groups, cutoff):
    """For fixed x, exact minimum prefix count subject to p <= cutoff."""
    known = np.zeros(p.shape[1], dtype=bool)
    known[x] = True
    value = p[x].sum(0)
    q = value[groups[0]]
    first = groups[0][opt.choose(q, groups)]
    start = int(value[first].sum())
    if start > cutoff:
        return None
    other = groups[0][opt.choose(q + 1000000 * ~known[groups[0]], groups)]
    order = np.argsort(value[other] - value[first], kind="stable")
    y = first.copy()
    for i in order:
        if known[other[i]]:
            raise_by = int(value[other[i]] - value[first[i]])
            assert raise_by >= 0
            if start+raise_by <= cutoff:
                y[i] = other[i]
                start += raise_by
    return (len(x)-int(known[y].sum()), start, list(map(int, x)), y.tolist())


def estimate(p, d, rows, cols, cutoff, rates, sweeps):
    """Support lines on the cost vs prefix frontier.

    A returned lower bound applies to *all* assignments in the current
    domains. Also return conditional certificates and candidate starts.
    No floating-point decisions and no need to assume strong duality.
    """
    left = opt.groups(rows)
    right = opt.groups(cols)
    x, xi, u = left
    y, yi, v = right
    a = p[np.ix_(x,y)].astype('q')
    b = d[np.ix_(x,y)].astype('q')
    assert a.shape == b.shape and a.max() <= 1 and b.max() <= 1
    assert a.min() >= 0 and b.min() >= 0
    assert len(x) <= 256 and len(y) <= 256 and max(len(rows),len(cols)) <= 32
    assert min(len(x),len(y)) > 0
    bounds = [np.zeros(len(t), dtype='q') for t in rows+cols]
    low = 0
    answers = []
    tries = set()
    # Remove all additive interactions before iterating. Actual costs
    # are kept intact for all certificate evaluations.
    def separate(c):
        r = c[:,yi].copy()
        s = (c[xi]-r[xi][:,v]).T
        gap = c-r[:,v]-s.T[u]
        return r,s,gap
    rx, sx, ax = separate(a)
    ry, sy, ay = separate(b)
    active = np.maximum.reduceat(np.maximum.reduceat(
        ((ax != 0)|(ay != 0)).astype('i'),xi,axis=0),yi,axis=1) != 0
    def spread(c, w, opposite, here, allowed):
        # c is current residual. For each variable fix it in turn and
        # compute the conditional minima against each outside variable.
        assert max(np.abs(w).max(), np.abs(c).max()) < 1 << 46
        m = np.minimum.reduceat(c, opposite[1], axis=1)
        total = w+m.sum(axis=1)
        k = np.minimum.reduceat(total, here[1])[here[2]]
        share = (total-k) // (1+allowed.sum(axis=1)[here[2]])
        h = (m-share[:,None])*allowed[here[2]]
        c -= h[:,opposite[2]]
        w += h.sum(axis=1)
        return total, h

    for r, s in rates:
        assert 0 <= r <= 256 and 1 <= s <= 256
        c = (r*ax+s*ay)*UNIT
        mr = (r*rx+s*ry)*UNIT
        ms = (r*sx+s*sy)*UNIT
        w = mr.sum(axis=1)
        z = ms.sum(axis=1)
        for it in range(1,sweeps+1):
            lscore, add = spread(c, w, right, left, active)
            mr += add
            rscore, add = spread(c.T, z, left, right, active.T)
            ms += add
            if it not in (1,5,16,40,sweeps):
                continue
            assert max(np.abs(mr).max(),np.abs(ms).max()) < 1 << 43
            # Rebuild the certificate directly. A bound is evaluated on
            # these reconstructed costs, not by the iterative estimates.
            residual = (r*a+s*b)*UNIT-mr[:,v]-ms[:,u].T
            assert np.array_equal(residual,c)
            limits = opt.conditional((residual,mr.sum(1),ms.sum(1)),rows,cols)
            per = [-((cutoff*r*UNIT-h)//(s*UNIT)) for h in limits]
            for j,vals in enumerate(per):
                np.maximum(bounds[j],vals,out=bounds[j])
            lo = max(int(q.min()) for q in per)
            low = max(low,lo)
            if it == sweeps or lo == low:
                answers.append((r,s,it,lo))
            def offer(ids, scores, origin, groups):
                proposal = tuple(ids[opt.choose(scores,origin)].tolist())
                tries.add((groups,proposal))
            offer(x,lscore,left,0)
            offer(y,rscore,right,1)
            offer(x,np.concatenate(per[:len(rows)]),left,0)
            offer(y,np.concatenate(per[len(rows):]),right,1)
        for score,ids in ((0,x),(1,y)):
            l,r0 = (left,right) if score==0 else (right,left)
            arr = r*a+s*b
            if score:
                arr=arr.T
            i,j = opt.improve(arr,l,r0,opt.choose(arr.sum(axis=1),l))
            tries.add((score,tuple(ids[i].tolist())))
            tries.add((1-score,tuple(r0[0][j].tolist())))
    low = max(low, max(int(q.min()) for q in bounds))
    return low, bounds, answers, sorted(tries)

def compact(p, domains, groups, cutoff, cap=4096):
    """Exhaust one side. Opposite variables can even use the full domains.

    For each tuple of fixed choices, minimizing the number of additional
    prefixes is an ordered list of independent unit improvements. Return
    None only if no tuple satisfies the cap.
    """
    free, start, _ = groups
    assert len(domains) == len(start) and 0 < len(start) <= 32
    pool = itertools.product(*domains)
    winner = None
    while True:
        chunk=list(itertools.islice(pool,cap))
        if not chunk:
            break
        x=np.array(chunk,dtype=int)
        chosen=np.zeros((len(chunk),p.shape[1]),dtype=bool)
        chosen[np.arange(len(chunk))[:,None],x]=True
        costs=np.zeros_like(chosen,dtype='i')
        for k in range(x.shape[1]):
            costs += p[x[:,k]]
        least=np.minimum.reduceat(costs[:,free],start,axis=1)
        cost=least.sum(axis=1)
        ok=cost<=cutoff
        if not ok.any():
            continue
        want=np.minimum.reduceat(np.where(chosen,costs,1000000)[:,free],start,axis=1)
        extra=np.sort(want-least,axis=1)
        possible=(cost[:,None]+np.cumsum(extra,axis=1)<=cutoff).sum(axis=1)
        index=int(np.where(ok,possible,-1).argmax())
        z=finish(p,x[index],groups,cutoff)
        assert z is not None and z[0]==len(domains)-possible[index]
        winner=z if winner is None else min(winner,z)
    return winner


def search(p, rows, cols, cutoff, example, limit=2000, steps=52, trace=None, tick=lambda:None):
    """Minimize excess. A valid assignment meeting the cap must be supplied.

    Only conditional lower bounds or exhaustive splits discard subtrees.
    Prices influence speed and proof strength, never validity. The first
    call compares several prices. Descendants reuse the strongest one.
    """
    rows = [np.array(z) for z in rows]
    cols = [np.array(z) for z in cols]
    n = len(rows)
    assert n == len(cols) and all(len(t) for t in rows+cols)
    m = len(p)
    assert p.shape == (m,m) and set(np.unique(p)) <= {0,1}
    assert all(sorted(e for d in side for e in d) == list(range(m)) for side in (rows,cols))
    c = np.empty(m,dtype=int)
    for i,g in enumerate(cols):
        c[g] = i
    d = edges_charged(c)
    x0, y0 = map(list,example)
    assert len(x0)==len(y0)==n and all(t in g for t,g in zip(x0+y0,rows+cols))
    best = opt.value(d,x0,y0),opt.value(p,x0,y0),x0,y0
    assert best[1] <= cutoff and limit>0
    proof = hashlib.sha256()
    full = opt.groups(cols), opt.groups(rows)
    done = set()
    def update(j,z,local=False):
        nonlocal best
        key = (j,tuple(map(int,z)))
        if key in done:
            return
        done.add(key)
        w = finish(p.T if j else p, list(z), full[j], cutoff)
        if w is None:
            return
        cost,pr,i,k = w
        x,y = (k,i) if j else (i,k)
        assert cost == opt.value(d,x,y) and pr == opt.value(p,x,y) <= cutoff
        prev = best
        best = min(best, (cost,pr,x,y))
        if local and best < prev:
            update(1-j,k,True)

    def neighbors():
        start = best
        for j,(arr,side) in enumerate([(start[2],rows),(start[3],cols)]):
            update(j,arr,True)
            for i,t in enumerate(side):
                for u in t:
                    if u!=arr[i]:
                        update(j,arr[:i]+[int(u)]+arr[i+1:],True)
        return best < start

    while neighbors():
        pass
    nodes = 0
    def visit(dom,rates,depth,inherited):
        nonlocal nodes
        if best[0] <= inherited or nodes >= limit:
            return min(inherited,best[0])
        nodes += 1
        if nodes % 16 == 0:
            tick()
        index = nodes
        a,b = dom[:n],dom[n:]
        sizes = [(math.prod(map(len,domain)),j) for j,domain in enumerate((a,b))]
        size,side = min(sizes)
        if size<=32000:
            sol = compact(p.T if side else p,(a,b)[side],full[side],cutoff)
            proof.update(repr((index,depth,[v.tolist() for v in dom],side,sol)).encode())
            if sol is not None:
                update(side,sol[2],True)
            return best[0]
        lower, values, rec, tries = estimate(p,d,a,b,cutoff,rates,steps if depth else 256)
        bound = max(inherited,lower)
        proof.update(repr((index,depth,[v.tolist() for v in dom],rec,bound)).encode())
        if lower < best[0]:
            before = best
            for j,z in tries:
                update(j,z,True)
            if before > best:
                while neighbors():
                    pass
        if trace:
            trace(index,depth,bound,best[0],sum(map(len,dom)),rec)
        if bound >= best[0]:
            return best[0]
        cut = [g[v < best[0]] for g,v in zip(dom,values)]
        assert all(len(z) for z in cut)
        _,_,_,ix = max((a3,a2,-abs(a0-a1),i) for i,(a0,a1,a2,a3) in enumerate(rec))
        pair = rec[ix][:2]
        # Adaptive price retuning on the largest changes of domain.
        second = [(1,1),(3,2),(2,1),(3,4),(1,2),(4,1)]
        if sum(map(len,cut))*4 < sum(map(len,dom))*3:
            return max(bound,visit(cut,[pair]+[v for v in second if v!=pair][:2],
                                    depth+1,bound))
        partial = [j for j,z in enumerate(cut) if len(z)>1]
        if not partial:
            update(0,[int(t[0]) for t in cut[:n]])
            return best[0]
        # Prefer high interaction and low branch count.
        _, graph = opt.factors(p+d,cut[:n],cut[n:])
        j = max(partial,key=lambda i:(len(graph[i]),-len(cut[i]),-i))
        work = sorted((int(q),int(v)) for q,v in zip(values[j],dom[j]) if q<best[0])
        results = []
        for z,val in work:
            if best[0] <= bound:
                return best[0]
            path = list(cut)
            path[j] = np.array([val])
            results.append(visit(path,[pair],depth+1,max(bound,z)))
        return min(best[0],min(results))

    rates = [(4,1),(5,2),(2,1),(3,2),(1,1),(3,4),(2,3),(1,2)]
    lo = visit(rows+cols,rates,0,0)
    assert 0 <= lo <= best[0] <= n
    return lo,best,nodes,proof.hexdigest()
