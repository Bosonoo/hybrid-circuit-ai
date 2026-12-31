"""Known answers for BICOLOR. No fitted weights or decisions are read."""
from itertools import permutations
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bicolor as geo
import bicolor_exam as exam


def enumerate_cycles(p, cells, allowed, pivot, a):
    """Exhaust ordered row and column lists independently, no group action."""
    r,c,_=cells[pivot]
    output = {}
    at = {z[:2]: i for i,z in enumerate(cells)}
    for n in range(2,p+1):
        words = list(permutations(set(range(p))-{c},n-1))
        for xs in permutations(set(range(p))-{r},n-1):
            left = (r,)+xs
            for ys in words:
                right = (c,)+ys
                aa = [at[x,y] for x,y in zip(left,right,strict=True)]
                bb = [at[left[j],right[(j+1)%n]] for j in range(n)]
                if not (set(aa[1:]+bb) <= allowed and all(cells[k][2]==a for k in aa[1:])):
                    continue
                symbols = {cells[k][2] for k in bb}
                if a not in symbols and len(symbols)==1:
                    b,=symbols
                    assert b not in output
                    output[b]=tuple(k for pair in zip(aa,bb,strict=True) for k in pair)
    return output


class Check(unittest.TestCase):
    def test_candidates(self):
        g=random.Random(772)
        for p in (3,5):
            for z in range(3):
                rows=g.sample(range(p),p)
                cols=g.sample(range(p),p)
                cells=[(rows[i],j,rows[(i+cols[j])%p])for i in range(p)for j in range(p)]
                g.shuffle(cells)
                for pivot in (0,p-1,p*p-1):
                    for a in set(rows)-{cells[pivot][2]}:
                        trial=geo.geometric(p,cells,rows,cols,[pivot],pivot,a)
                        self.assertEqual(sorted(map(len,trial.values())),list(range(4,2*p,2)))
                        for allowed in (set(range(p*p))-{pivot},
                                        set(g.sample(range(p*p),p*p-3))-{pivot}):
                            brute=enumerate_cycles(p,cells,allowed,pivot,a)
                            path={b:seq for b,seq in trial.items() if set(seq[1:])<=allowed}
                            self.assertEqual(path,brute)
                            self.assertEqual(path,geo.search(cells,allowed,pivot,a))
                            for b,w in path.items():
                                geo.certify(cells,allowed,a,b,w)

    def test_sources(self):
        g=random.Random(441)
        for p in range(3,8):
            for trial in range(3):
                edges=[(i,j)for i in range(p)for j in range(p) if i==j or g.random()<.55]
                g.shuffle(edges)
                missing=sorted(set((i,j)for i in range(p)for j in range(p))-set(edges))
                total=0
                used=[set()for _ in missing]
                for mu in permutations(range(p)):
                    if not all(v in edges for v in enumerate(mu)):
                        continue
                    total+=1
                    for q,(i,j) in enumerate(missing):
                        e=edges.index((i,mu[i]))
                        f=edges.index((mu.index(j),j))
                        used[q].add(e*len(edges)+f)
                for rev in (False,True):
                    self.assertEqual(exam.supports(p,edges,missing,rev),
                                     (list(map(sorted,used)),total))

    def test_decisions(self):
        # 3 by 3, change 0 to 2 or 1. Either copy needs a different square.
        cells=[(i,j,(i+j)%3)for i in range(3)for j in range(3)]
        okay=set(range(1,9))
        p={("left",0,1):(2,(0,1,4,3)),("right",0,2):(1,(0,2,8,6))}
        given=([0],[2],[1],0)
        def run(l,r):
            doc,rows=exam.classify(given,dict(left=l,right=r),p,okay,cells)
            self.assertEqual(len(rows),2)
            return tuple(doc[k] for k in ("F","L","R","union","both"))
        full=okay|{0}
        self.assertEqual(run(full,full),(1,1,1,1,1))
        self.assertEqual(run(full-{1},full),(1,0,1,1,0))
        self.assertEqual(run(full-{1},full-{6}),(1,0,0,0,0))
        self.assertEqual(run(full,okay),(0,0,0,0,0))
        with self.assertRaises(AssertionError):
            geo.certify(cells,okay,1,2,p["left",0,1][1])

    def test_tie_and_last_pair(self):
        supp=[[0,1],[2,3,4],[5,6]]
        self.assertEqual(exam.stable([2,2,1,1,23,4,7],supp,[2,1,4]),{0})
        self.assertEqual(exam.stable([2,2,1,1,1,4,4],supp,[2,1,4],True),{0,1,2})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    unittest.main()
