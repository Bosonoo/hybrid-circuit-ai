"""Independent small checks of LOSSPACK and of the tangential bound."""
from fractions import Fraction as F
from itertools import product,combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import losspack as lp
from test_sourcehull import by_bases
from test_budgetread import plain


def small_sets():
    for width,rivals in ((1,2),(2,1)):
        words = list(product(range(rivals+1),repeat=width))
        for j in range(1,1<<len(words),2):
            old = [w for i,w in enumerate(words) if j & (1<<i)]
            for k in range(2,1<<len(words)):
                new = [w for i,w in enumerate(words) if k & (1<<i)]
                yield lp.sh.encode(old,new,rivals)


def crossing(cols,harms):
    # Enumerate every packing vertex, then every possible linear crossing
    # on a one-dimensional probability simplex, including endpoints.
    H = tuple(map(max,zip(*harms)))
    assert len(H)<=2
    L = lp.losses(cols)
    groups = []
    for h in harms:
        hot = [i for i,x in enumerate(h) if x == 1]
        matrix = [tuple(-c[i] for i in hot) for c in L]
        if any(not any(c) for c in matrix):
            continue
        pool = by_bases(matrix,(-1,)*len(hot))
        options = [tuple(F(lp.sh.dot(row,z[:-1]),z[-1]) for row in zip(*L))
                   for z in pool]
        groups.append(options)
    if not groups:
        return []
    points = {F(0),F(1)}
    for g,h in combinations([v for u in groups for v in u],2):
        a,b = g[0]-h[0],g[-1]-h[-1]
        if a*b<0:
            points.add(b/(b-a))
    table = []
    for x in points:
        def projection(y):
            return x*y[0]+(1-x)*y[-1]
        a = min(max(map(projection,u)) for u in groups)
        table.append((a,projection(H)))
    return table


def prior_levels(cols,harms):
    H = tuple(map(max,zip(*harms)))
    levels = []
    for b in (1,2):
        now = []
        for h in harms:
            now.append([tuple(F(lp.sh.dot(r,z[:-1]),b*z[-1]) for r in zip(*cols))
                        for z in plain(cols,h,b)])
        levels.append(now)
    for mu in (F(1,4),F(1,2)):
        for b,g in enumerate(levels,1):
            price = max(lp.sh.price([*a,(mu,)*len(H)],H)[0] for a in product(*g))
            yield mu,F(1,1+b)-1/(1+price)


class LossEnvelope(unittest.TestCase):
    def test_lines(self):
        n,skipped = 0,0
        for cols,h in small_sets():
            oracle = crossing(cols,h)
            if not oracle:
                with self.assertRaises(ValueError):
                    lp.bounds(cols,h)
                skipped += 1
                continue
            out = lp.bounds(cols,h)
            self.assertEqual(out,lp.bounds(cols,h,reverse=True))
            for d in out[0]:
                c = max(a for a,r in oracle if r==1)
                self.assertEqual(c,d["c"])
                self.assertEqual(d["tilted"],max(a-d["k"]*(1-r) for a,r in oracle))
            hi = {d["mu"]:d["high"] for d in out[0]}
            for mu,lower in prior_levels(cols,h):
                self.assertLessEqual(lower,hi[mu])
            n += 1
        self.assertEqual(n+skipped,136)
        self.assertGreater(min(skipped,n),0)

    def test_solved(self):
        for old in (((0,),),((0,),(1,)),((0,),(1,),(2,))):
            cols,h = lp.sh.encode(old,[(1,),(2,)],2)
            out,p = lp.bounds(cols,h)
            c = F(3,2) if len(old)==3 else 1
            if c>1:
                self.assertEqual(p,(F(1,2),F(1,2)))
            self.assertTrue(all(d["equal"] and d["c"]==c for d in out))
            self.assertEqual([d["low"] for d in out],
                             [F(2,15), F(1,15)] if c>1 else [0,0])

    def test_endpoint_and_tangent(self):
        for a,r,c in product([1,F(6,5),F(7,4),F(5,2),4],
                             [F(i,8) for i in range(9)], [1,F(3,2),3]):
            for mu in (F(1,10),F(1,4),F(1,2),F(4,5)):
                slope = (1-mu)/(2*c-1+mu)**2
                plane = lp.gap(c,1,mu)+slope*(a-c-lp.tangent(c,mu)*(1-r))
                bound = lp.gap(a,r,mu)
                self.assertLessEqual(bound,plane)
                for j in range(9):
                    w = mu+(1-mu)*F(j,8)
                    self.assertLessEqual(lp.gap(a,r,w),max(0,bound))

    def test_no_bound(self):
        cols,h = lp.sh.encode([(0,0),(1,0),(0,1)],[(0,1),(1,0)],1)
        with self.assertRaisesRegex(ValueError,"bounded"):
            lp.bounds(cols,h)


if __name__=="__main__":
    unittest.main()
