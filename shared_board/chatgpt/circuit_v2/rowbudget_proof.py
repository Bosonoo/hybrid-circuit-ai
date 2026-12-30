"""Arithmetic-only checker for all 144 extremal decisions.

No program from the LP solver, the original computation or the model is
imported. The dual inputs are untrusted. Only sums, comparisons and rational arithmetic
are necessary. Use standalone Python with assertions enabled.
"""
from collections import defaultdict, Counter
import csv
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

DIR = Path(__file__).resolve().parent/"metrics"
HALF = F(1,2)


def records(name):
    with (DIR/(name+"_001.csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def words(row):
    def split(s):
        assert s[0]=="w"
        w = s[1:].split(".")
        assert w == sorted(set(w)) and all(k.isalpha() and k.islower() for k in w)
        return w
    old = split(row["previous"])
    new = split(row["current"])
    assert old[0]=="a"*len(old[0]) and old[0] not in new
    assert len({len(s) for s in old+new})==1
    return old,new


def arrays(old,new):
    # Full profiles, ordered by site then rival. The 26th alternative can
    # be absent from both sets. It is still included in the comparison.
    archive, current = [],[]
    keys = []
    def adv(s,j,l):
        return 1 if s[j]=="a" else -int(ord(s[j])-97==l)
    for j in range(len(old[0])):
        for l in range(1,27):
            c = [adv(s,j,l) for s in old]
            h = [-adv(s,j,l) for s in new]
            if (c,h) in keys:
                continue
            keys.append((c,h))
            archive.append(c)
            current.append(h)
    return list(zip(*archive)),list(zip(*current))


def certify(r,old,new):
    """Check all original comparisons before any duplicate compression."""
    n = int(r["min_rows"])
    assert n in (2,3)
    A,B = int(r["old_left"]),int(r["old_right"])
    assert 0 < A < B < len(old)
    def cell(s,k):
        j,l = k
        return 1 if s[j]=="a" else -int(ord(s[j])-97==l)
    k = int(r["site_k"]),int(r["rival_k"])
    l = int(r["site_l"]),int(r["rival_l"])
    assert all(0<=a<len(old[0]) and 1<=b<=26 for a,b in (k,l))
    assert k != l
    # These numbers are twice the row entries. A third row, if used,
    # is one quarter of the target, supported by empty mass.
    def row(symbol,index):
        return 1+cell(symbol,index)
    assert [row(w,j) for w in (old[A],old[B]) for j in (k,l)] == [0,1,1,0]
    assert all(any(cell(w,j)==-1 for w in new) for j in (k,l))
    all_k = [(a,b) for a in range(len(old[0])) for b in range(1,27)]
    if n==2:
        assert all(row(old[A],j)+row(old[B],j)>=1 for j in all_k)
    for w in new:
        assert any(all(row(s,j) >= -cell(w,j) for j in all_k) for s in (old[A],old[B]))


def inequality(claim,cols,harms,i,j):
    """Check a lower bound f(d)>=c on one constrained convex hull.

    Test f(C) - c >= y'(2 C - h) + z(1/2 - C_i - C_j)
    at zero and all old pure columns. The last term is used only in
    the equal-projection case. Use nonnegative y,z throughout.
    """
    which = claim["job"]
    assert which in ("left","right","tie","single","force_i","force_j","limit")
    u = int(claim["word"])
    assert 0 <= u < len(harms)
    h = harms[u]
    c = F(claim["lower"])
    den = int(claim["denominator"])
    assert claim["weights"][0]=="w" and den>0
    y = list(map(int,claim["weights"][1:].split(".")))
    z = int(claim["equal"])
    assert len(y)==len(h) and min(*y,z)>=0
    if which in ("left","right","tie","single"):
        assert z==0
    k = int(claim["outside"])
    assert (0<=k<len(h)) if which=="limit" else k==-1
    for column in [*cols,(0,)*len(h)]:
        a,b = column[i],column[j]
        f = {"single":a,"force_i":a,"force_j":b,"limit":-column[k]}.get(which,a+b)
        right = sum(w*(2*v-r) for w,v,r in zip(y,column,h))
        assert den*(f-c)>=right+z*(HALF-a-b)
    if which in ("left","right"):
        assert h[i if which=="left" else j]==1 and c>=HALF
    return which,c,u,k


def cannot_use_two(old,new,claims):
    cols, harms = arrays(old,new)
    hot = [k for k,h in enumerate(zip(*harms)) if 1 in h]
    groups = defaultdict(list)
    for r in claims:
        groups[int(r["i"]),int(r["j"])].append(r)
    n = 0
    strict = 0
    for i,j in combinations(hot,2):
        n += 1
        proofs = [inequality(r,cols,harms,i,j) for r in groups.pop((i,j))]
        # If p>1/2, the h hitting i forces d_i>=1/2 and d_i+d_j>=1/2.
        # Therefore p*d_i + (1-p)*d_j >1/4. Reverse handles p<1/2.
        assert [p[0] for p in proofs[:2]]==["left","right"]
        if max(p[1] for p in proofs if p[0] in ("left","right","tie")) > HALF:
            assert len(proofs)==2 or (len(proofs)==3 and proofs[2][0]=="tie")
            strict += 1
            continue
        # Only p=1/2 is left. Force two different points on the line,
        # then bound an outside coordinate at their unique midpoint.
        assert [p[0] for p in proofs[2:]]==[
            "force_i","force_j","limit","force_j","force_i","limit"]
        for a,b,c in (proofs[2:5],proofs[5:8]):
            assert a[2]==b[2]==c[2] and a[1]>=HALF and b[1]>=0
        assert proofs[4][3]==proofs[7][3]
        assert -proofs[4][1]-proofs[7][1]<HALF
    assert not groups
    return n,n-strict


def index(row):
    return 3*int(row["pair"])+int(row["role"])


def impossible(old,new,claims):
    """A short positive linear combination rules out every row count."""
    cols, harms = arrays(old,new)
    hot = {k for k,h in enumerate(zip(*harms)) if 1 in h}
    bounds = defaultdict(dict)
    coefficients = {}
    for r in claims:
        i = int(r["i"])
        assert i in hot and int(r["j"])==-1
        job,c,u,_ = inequality(r,cols,harms,i,-1)
        assert job=="single" and i not in bounds[u]
        bounds[u][i] = c
        a = F(r["coefficient"])
        assert a>0 and coefficients.setdefault(u,a)==a
    assert all(set(row)==hot for row in bounds.values())
    assert sum(coefficients.values())<4
    for i in hot:
        assert sum(row[i]*coefficients[u] for u,row in bounds.items())>=1


def check():
    if not __debug__:
        raise RuntimeError("enable assertions")
    data = records("sourcehull_inputs")
    counts = records("rowbudget_counts")
    duals = records("rowbudget_duals")
    limits = defaultdict(list)
    for r in records("rowbudget_impossible"):
        limits[index(r)].append(r)
    details = defaultdict(list)
    for r in duals:
        details[index(r)].append(r)
    numbers = Counter()
    pairs, special, single = 0,0,0
    assert len(data)==len(counts)==144
    for idx,(input_row,candidate) in enumerate(zip(data,counts)):
        assert index(input_row)==index(candidate)==idx
        old,new = words(input_row)
        # At b=1 only pure words matching all incoming errors may enter.
        only = sum(sum(all(a=="a" or b=="a" for a,b in zip(w,v)) for v in old)==1
                   for w in new)
        assert only and only==int(candidate["only_target"])
        single += only
        n = int(candidate["min_rows"])
        numbers[n] += 1
        if n == -1:
            impossible(old,new,limits.pop(idx))
            continue
        certify(candidate,old,new)
        if n==3:
            a,b = cannot_use_two(old,new,details.pop(idx))
            assert (a,b)==(int(candidate["supports"]),int(candidate["survive"]))
            pairs += a
            special += b
    assert not details and not limits
    assert numbers == {2:137,3:3,-1:4}
    assert (pairs,special,single,len(duals)) == (814,6,1474,1667)
    return pairs,special,single,len(duals)


if __name__ == "__main__":
    print("checked supports, midpoints, singleton restrictions, inequalities",check())
