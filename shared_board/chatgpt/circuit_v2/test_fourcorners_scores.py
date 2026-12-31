"""Independent FOURCORNERS fixtures with exhaustive and simultaneous tests."""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import random
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fourcorners_cases as c
import fourcorners_scores as grade
import fourcorners_enumerate as sweep
import fourcorners_exam as reveal
from exception_sources import Audit


def exact(n, edges, rects, tests):
    """Enumerate all permutations, with no assumption about the support."""
    lookup = {ij:j for j,ij in enumerate(edges)}
    count = [Counter() for _ in tests]
    for p in permutations(range(n)):
        if not all((i,k) in lookup for i,k in enumerate(p)):
            continue
        r = [lookup[i,k] for i,k in enumerate(p)]
        s = [lookup[p.index(k),k] for k in range(n)]
        for t, answers in enumerate(tests):
            hits = [all(answers[r[u],s[v]] for u,v in corners) for corners in rects]
            count[t][sum(2**j for j,h in enumerate(hits) if h)] += 1
    return [[row[i] for i in range(2**len(rects))] for row in count]


class Rectangles(unittest.TestCase):
    def compare(self,n,edges,rects,tests):
        matrices = np.asarray(tests,dtype=np.bool_)
        wanted = exact(n,edges,rects,matrices)
        self.assertTrue(sum(wanted[0]))
        for backwards in (False, True):
            d = sweep.distribution(n,edges,rects,matrices,backwards,13 if backwards else 29)
            self.assertEqual(wanted,d.tolist())
            graph = Audit(n,edges,backwards)
            supports = []
            for group in rects:
                supports.append([[(i,pair) for i,pair,ok in graph.support(ij) if ok] for ij in group])
            for row,table in zip(wanted,matrices,strict=True):
                score = grade.extrema(graph,supports,table.flatten())
                _,a,b,x,_ = sweep.packet(row)
                flags = "f"+"".join(str((x>>j)&1) for j in range(len(rects)))
                self.assertEqual(score,dict(F4=x.bit_count(), W4=a, B4=b, fixed=flags))
                sparse = {p:bool(table.flat[p]) for rect in supports
                          for items in rect for p,_ in items}
                self.assertEqual(grade.extrema(graph,supports,sparse),score)
        return wanted

    def test_repeated(self):
        g = random.Random(190330)
        for n in (5,6,7,8):
            rects = [c.sites((0,1,2,3)), c.sites((2,3,0,1))]
            if n >= 6:
                rects.append(c.sites((4,5,4,5)))
            skip = set().union(*rects)
            edges = [r for r in product(range(n),repeat=2) if r not in skip]
            g.shuffle(edges)
            tests = [[[g.random()<p for _ in edges] for _ in edges]
                     for p in [0,1]+[.22,.5,.7,.8,.9,.97]*4]
            self.compare(n,edges,rects,tests)

    def test_alternating_completions(self):
        # Only two matchings. Each permits one complete block, never both.
        groups = [c.sites((0,1,0,1)), c.sites((2,3,2,3))]
        n = 6
        p = (2,3,4,5,0,1)
        q = (4,2,5,0,1,3)
        edges = sorted(set(enumerate(p))|set(enumerate(q)))
        m = np.zeros((len(edges),len(edges)),bool)
        for perm,group in zip((p,q),groups,strict=True):
            for i,j in group:
                m[edges.index((i,perm[i])), edges.index((perm.index(j),j))] = True
        counts = self.compare(n,edges,groups,[m])[0]
        self.assertEqual(counts,[0,1,1,0])

    def test_sparse_diagonals(self):
        # A single alternating cycle. The two matchings both hit all
        # corners. Combining the first diagonal of one with the last
        # of the other forces an off-diagonal pair outside support.
        n = 6
        p, q = (2,3,4,5,0,1), (4,2,5,0,1,3)
        edges = sorted(set(enumerate(p)) | set(enumerate(q)))
        corners = c.sites((0,1,0,1))
        for backwards in (False, True):
            g = Audit(n, edges, backwards)
            groups = [[(i,z) for i,z,ok in g.support(ij) if ok] for ij in corners]
            hits = {i:True for choices in groups for i,_ in choices}
            self.assertEqual(len(hits),8)
            good, bad = grade.rect_events(g, groups, hits)
            expect = {frozenset(edges.index((i,m[i])) for i in range(n)
                                if i in (0,1) or m[i] in (0,1)) for m in (p,q)}
            self.assertEqual((good, bad),(expect,set()))
            # Missing a feasible observation remains an error.
            del hits[groups[1][0][0]]
            with self.assertRaises(KeyError):
                grade.rect_events(g,groups,hits)

    def test_direct_and_ties(self):
        edges = [(0,2),(1,3),(2,0),(3,1)]
        g = Audit(4,edges)
        sides = c.sites((0,1,0,1))
        support = [[(i,s) for i,s,z in g.support(ij) if z] for ij in sides]
        labels = [(1,2),(2,1),(2,1),(1,2)]
        answers = [[0]*16 for _ in range(2)]
        for q,pair in zip(labels,support,strict=True):
            for h in range(2):
                answers[h][pair[0][0]] = q[h]
        def tally():
            return [r["F4"] for _,r in grade.blocks(g,support,labels,answers,[(0,1,2,3)])]
        self.assertEqual(tally(),[1,1,1])
        answers[1][0]=2
        self.assertEqual(tally(),[1,0,0])
        answers[1][0]=0
        answers[0][support[2][0][0]]=23
        self.assertEqual(tally(),[0,0,1])

    def test_panels(self):
        ex = reveal.examiner()
        self.assertEqual(ex.PREFIX,grade.PREFIX)
        self.assertEqual(len(ex.grid.fixed()),11)
        self.assertEqual(len(grade.control_set()),22)
        self.assertIs(ex.c,c)
        self.assertEqual(len(c.order()),36)
        self.assertEqual(sweep.ind.PREFIX, grade.PREFIX)
        self.assertEqual(len(sweep.ind.c.TABLES),3)


if __name__ == "__main__":
    unittest.main()
