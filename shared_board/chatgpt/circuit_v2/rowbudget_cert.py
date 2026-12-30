"""Generate small linear certificates for the three two-row impossibilities.

Reader-facing verification is independent in rowbudget_proof.py. The
tableau here is used only to discover nonnegative combinations. A failing
check ends the procedure. No measured probe scores enter this program.
"""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import argparse
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rowbudget import br, sh, letters, read, csv_file, unpack, setup


def find(cols, h, i, j, objective, outside, bound):
    """Certify min f(d) where 2d>=h and optionally d_i+d_j<=1/2.

    Add zero as a true convex vertex. Maximize v for which
    f(c)+3 >= v + lambda dot (2c-h) + z(1/2-c_i-c_j)
    at each such vertex. The shift 3 keeps all RHS strictly positive.
    """
    endpoint = objective not in ("left","right","tie","single")
    def value(c):
        if objective in ("force_i","single"):
            return c[i]
        if objective=="force_j":
            return c[j]
        if objective=="limit":
            return -c[outside]
        return c[i]+c[j]

    # Basic sum of two comparisons, avoiding a pivot program where possible.
    if not endpoint and objective!="single" and F(h[i]+h[j],2) >= bound:
        y = [0]*len(h)
        y[i],y[j] = 1,1
        return y,0,2,bound
    points = []
    for c in (*cols,(0,)*len(h)):
        inequality = [2*x-z for x,z in zip(c,h)]
        if endpoint:
            inequality.append(F(1,2)-c[i]-c[j])
        points.append(tuple(F(k,value(c)+3) for k in (*inequality,1)))
    obj = (0,)*(len(points[0])-1)+(1,)
    val, u, t, _ = sh.price(points,obj)
    assert val is not None and val >= bound+3 and min(u)>=0 and t
    return u[:len(h)],(u[-2] if endpoint else 0),t,(val-3 if objective=="limit" else bound)


def prove(idx, reverse=False):
    r = read("sourcehull_inputs")[idx]
    old,new = unpack(r["previous"]),unpack(r["current"])
    cols,h,coords = letters(old,new)
    hot = [k for k,row in enumerate(zip(*h)) if max(row)==1]
    groups = [br.alternatives(cols,t,2,lambda:None,reverse)[0]for t in h]
    failures = [d for d in read("rowbudget_obstructions")
                if (d["pair"],d["role"]) == (r["pair"],r["role"])]
    forced = {(coords.index((int(q["site_i"]),int(q["letter_i"]))),
               coords.index((int(q["site_j"]),int(q["letter_j"])))):q for q in failures}
    records = []
    for i,j in combinations(hot,2):
        def add(z,job,lower,outside=-1):
            y,a,t,lower = find(cols,h[z],i,j,job,outside,lower)
            weights = "w"+".".join(str(v) for v in y)
            records.append(dict(pair=r["pair"],role=r["role"],i=i,j=j,job=job,word=z,
                                outside=outside,lower=str(lower),weights=weights,
                                equal=a,denominator=t))
        scores = [min(d[i]+d[j] for d in g) for g in groups]
        ceilings = []
        for k,side in ((i,"left"),(j,"right")):
            val,z = max((s,t) for t,s in enumerate(scores) if h[t][k]==1)
            assert val>=F(1,2)
            add(z,side,val)
            ceilings.append(val)
        if max(ceilings)>F(1,2):
            assert (i,j) not in forced
            continue
        if max(scores)>F(1,2):
            add(scores.index(max(scores)),"tie",max(scores))
            continue
        # A second pair of constraints now shows that no line can
        # have all three required reads. Certify these without vertices.
        q = forced.pop((i,j))
        k = coords.index((int(q["failed_site"]),int(q["failed_letter"])))
        high = F(0)
        for name in ("i","j"):
            z = int(q["harm_"+name])
            add(z,"force_"+name,F(1,2))
            add(z,"force_"+("j" if name=="i" else "i"),F(0))
            add(z,"limit",F(-1),k)
            high -= F(records[-1]["lower"])
        assert high == 2*F(q["midpoint"]) < F(1,2)
    assert not forced
    return records


def exclude(idx, reverse=False):
    """If F=4, the entire multiplier mass must be on observable rivals.

    Under that restriction even the relaxation with componentwise minima
    is sufficient on the four exceptional dictionaries. Its optimal dual
    supplies a short vector of nonnegative weights on incoming harms.
    """
    r = read("sourcehull_inputs")[idx]
    old,new = unpack(r["previous"]),unpack(r["current"])
    cols,h,coords = letters(old,new)
    hot = [k for k,row in enumerate(zip(*h)) if max(row)==1]
    groups = [br.alternatives(cols,t,2,lambda:None,reverse)[0]for t in h]
    M = [tuple(min(d[i] for d in g) for i in hot) for g in groups]
    val, _, _, (_,v,_) = sh.price(M,(1,)*len(hot))
    assert 0 < val < 4 and all(x>=0 for x in v)
    rows = []
    for z,weight in enumerate(v):
        if weight==0:
            continue
        for i,lower in zip(hot,M[z]):
            y,a,s,c = find(cols,h[z],i,-1,"single",-1,lower)
            assert not a and c==lower
            rows.append(dict(pair=r["pair"],role=r["role"],i=i,j=-1,job="single",word=z,
                             outside=-1,lower=str(c),weights="w"+".".join(map(str,y)),equal=0,
                             denominator=s,coefficient=str(val*weight/sum(v))))
    return rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    args = parser.parse_args()
    setup()
    cases = [3*int(r["pair"])+int(r["role"]) for r in read("rowbudget_counts")
             if r["min_rows"]=="3"]
    output = {i:prove(i,args.reverse) for i in (cases[::-1] if args.reverse else cases)}
    rows = [row for i in cases for row in output[i]]
    csv_file(rows,HERE/"metrics/rowbudget_duals_001.csv",args.write)
    other = [3*int(r["pair"])+int(r["role"]) for r in read("rowbudget_counts")
             if r["min_rows"]=="-1"]
    blocks = {i:exclude(i,args.reverse) for i in (other[::-1] if args.reverse else other)}
    csv_file([r for i in other for r in blocks[i]],HERE/"metrics/rowbudget_impossible_001.csv",
             args.write)
