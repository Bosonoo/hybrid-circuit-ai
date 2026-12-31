"""RULEPATCHR. Cross-check the two recounts without accessing any fitted model."""
from itertools import permutations, product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rulepatchr_cases as c
import rulepatchr_enumerate as en
import rulepatchr_scores as sc
import rulepatch_cover as cv
from exception_sources import Audit


def brute(n, edges, targets, labels, replies):
    """Independent permutation enumeration of both tests and copy opportunities."""
    pos = {e: j for j, e in enumerate(edges)}
    k = len(pos)
    reached = [dict() for _ in targets]
    totals = []
    for assignment in permutations(range(n)):
        if not all(z in pos for z in enumerate(assignment)):
            continue
        a = b = 0
        for r, (x, y) in enumerate(targets):
            e = pos[x, assignment[x]]
            f = pos[assignment.index(y), y]
            hit = True
            copy = False
            for j, alphabet in enumerate(replies):
                hit &= alphabet[k*e + f] == labels[r][j]
                copy |= labels[r][j] in (alphabet[k*e + e], alphabet[k*f + f])
            reached[r][e, f] = (int(hit), int(hit and not copy), int(copy))
            a += int(hit)
            b += int(hit and not copy)
        totals.append((a, b))
    return totals, reached


class Checks(unittest.TestCase):
    def test_synthetic_panels(self):
        """Test flags, copy charge and complete histograms on small random graphs."""
        gen = random.Random(106271)
        for n in range(3, 8):
            for _ in range(5):
                cells = list(product(range(n), repeat=2))
                goals = [(i, (i + 1) % n) for i in range(n)]
                edges = [(i, j) for i, j in cells if
                         (i, j) not in goals and (i == j or gen.random() < 0.62)]
                gen.shuffle(edges)
                k = len(edges)
                labels = [gen.sample(range(n), 2) for i in range(n)]
                issued = [[gen.randrange(n + 1) for p in range(k*k)] for _ in (0,1)]
                for p, (i, _) in enumerate(edges):
                    for q, (_, j) in enumerate(edges):
                        if j == (i+1) % n and gen.random() < .5:
                            for d in (0,1):
                                issued[d][k*p + q] = labels[i][d]
                totals, seen = brute(n, edges, goals, labels, issued)
                full = np.zeros((2,k,k), np.bool_)
                for observations in seen:
                    for (i,j), (yes, clean, _) in observations.items():
                        full[:,i,j] = yes,clean
                expected = np.zeros((2,n+1,n+1), np.int64)
                for r in (0,1):
                    xs = [a[r] for a in totals]
                    expected[r,:,0] = np.bincount(xs, minlength=n+1)
                for reverse in (False, True):
                    graph = Audit(n, edges, reverse)
                    support = sc.select_sources(graph, goals)
                    m, details = sc.tests(graph, support, labels, issued, reverse)
                    for j, z in enumerate(seen):
                        self.assertEqual({divmod(i,k) for i,_ in support[j]}, set(z))
                        self.assertEqual(details[j]["copied"],sum(v[2] for v in z.values()))
                        self.assertEqual(details[j]["support"],len(z))
                    for r, s in enumerate(("", "s")):
                        self.assertEqual(m["F"+s],sum(all(v[r] for v in z.values()) for z in seen))
                        self.assertEqual(m["W"+s],min(t[r] for t in totals))
                        self.assertEqual(m["B"+s],max(t[r] for t in totals))
                    hist, _, _ = cv.enumerate_scores(
                        n,edges,(goals[:-1],goals[-1:]),full,(1,1),[],reverse=reverse,cap=11)
                    for r in (0,1):
                        counts = np.zeros(n+1,np.int64)
                        for i,j in zip(*np.nonzero(hist[r]), strict=True):
                            counts[i+j] += hist[r,i,j]
                        np.testing.assert_array_equal(counts,expected[r,:,0])

    def test_worst_not_fixed(self):
        # Exactly two perfect matchings. Each gets one win on a different target.
        edges = [(i,i) for i in range(3)] + [(i,(i+1)%3) for i in range(3)]
        graph = Audit(3,edges)
        groups = sc.select_sources(graph,[(0,2),(1,0)])
        given = [[(pair, (min(pair) < 3) == (i==0)) for _,pair in group]
                 for i,group in enumerate(groups)]
        self.assertEqual(sc.exchange(graph,given)[:3], (0,1,1))

    def test_vectorized_grid(self):
        # A fictitious pair returns its own practice exception on every cross
        # and a tie on every diagonal. Only the non-reversed native cut works
        # reliably. The labels here check a scorer and never enter training.
        table = c.TABLES[0]
        frames, natural = {}, {}
        edges = [(i,j) for i,j,_ in c.full(table)[300:415]]
        for t,s,a in c.order():
            if t != table:
                continue
            labels = {tuple(v[:2]):v[2] for block in c.decks(t,a,True) for v in block}
            ideal = np.array([[labels[x,y] for _,y in edges] for x,_ in edges])
            np.fill_diagonal(ideal,23)
            for cut in c.principal_masks():
                frames[t,s,a,cut] = ideal if cut=="physical" and not a.endswith("0") else (
                    np.full_like(ideal,23))
            natural[t,s,a] = np.array([labels[i,j] for i,j,_ in c.full(table)])
            natural[t,s,a][300:415] = 23
        _, groups, values = en.grouping(table,frames,natural)
        i,j = groups[0][0]
        valid = [(p,q)for p,(x,_) in enumerate(edges)
                 for q,(_,y) in enumerate(edges) if (x,y)==(i,j)]
        for s in c.STARTS:
            hit, copy, scores = values[table,s,1,"physical"]
            self.assertTrue(valid and all(hit[p,q] and not copy[p,q] for p,q in valid))
            self.assertEqual((scores["X0"],scores["common"],scores["Y0"]), (23,277,114))
            self.assertFalse(values[table,s,0,"physical"][0].any())
            self.assertFalse(values[table,s,1,"cut5_reverse"][0].any())

    def test_summary(self):
        rows = []
        for t,s,h,m in product(c.TABLES,c.STARTS,(0,1),sc.control_set()):
            ok = h and m=="physical"
            v = 16 if ok else 15 if h and m=="cut5_reverse" else 3
            rows.append(dict(table=t, seed=s, decay=h, split=m, common=277, X0=23,
                             Y0=0, upper_y=0, F=v, W=v, B=v, Fs=v-1, Ws=v, Bs=v,
                             ever_clean=v, never_copy=15, always_copy=1, sometimes_copy=7))
        for z in sc.comparisons(rows):
            self.assertEqual((z["D"],z["Ds"],z["Hs"],z["primary"]),(1,0,1,1))
            self.assertEqual((z["original"],z["best"],z["random"]),(3,15,15))
        rows[0]["common"] -= 1
        self.assertEqual(sum(z["primary"] for z in sc.comparisons(rows)), 8)


if __name__ == "__main__":
    unittest.main()
