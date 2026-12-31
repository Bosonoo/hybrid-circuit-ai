"""Independent small-instance tests for SAMEORDER. No trained data."""
from itertools import permutations, product
from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import sameorder_run as run
import sameorder_exact as exact
import sameorder_count as counts


def direct(n,w):
    # Build pair sets from the permutation, without calling the order scorer.
    return min(sum(w.get((r,s),0) for j,r in enumerate(p) for s in p[:j])
               for p in permutations(range(n)))


class Orders(unittest.TestCase):
    def test_weighted_optimum(self):
        g=random.Random(875)
        for n in range(2,8):
            for i in range(7):
                w={}
                for x,y in product(range(n),range(n)):
                    if x<y and g.random()<.73:
                        w[g.choice(((x,y),(y,x)))]=g.randrange(1,10**6)
                val,order=exact.solve(n,w)
                self.assertEqual(val,direct(n,w))
                self.assertLessEqual(exact.cycle_bound(set(range(n)),w,val+1),val)
                self.assertLessEqual(exact.four_bound(exact.matrix(n,w),list(range(n)),val+1),val)
                exact.prove(n,w,val,order)
                inv={(v,u):q for (u,v),q in w.items()}
                self.assertEqual(exact.solve(n,inv)[0],val)
                exact.prove(n,inv,val,order[::-1])

    def test_strict_gap(self):
        edges=[(0,2),(0,3),(1,2),(1,3),(2,0),(3,1)]
        block=(0,1,0,1)
        places=list(product(range(2),range(2)))
        n,support=counts.census(4,edges,places)
        self.assertEqual(n,2)
        groups=run.roles(edges,block)
        for mask in range(256):
            hit=lambda diag,x,y: bool(mask & 1<<(2*x+(y-4)))
            vertices,arcs=run.graph(groups,support,hit)
            # Two assignments of the row donors. Column donors are pinned.
            patterns=[[hit(None,x,y) for x in sel for y in (4,5)]
                      for sel in ((0,3),(1,2))]
            total=sum(map(sum,patterns))
            local=sum(map(all,patterns))
            self.assertEqual(sum(arcs.values()),total)
            result=run.block_record((0,1,1,"demo","paired"),0,vertices,arcs,local,lambda:None)
            if mask==51:
                self.assertEqual((total,local,result["S"]),(4,0,1))
            if mask==255:
                self.assertEqual((total,local,result["S"]),(8,2,2))
            if mask in (0,1,51,85,170,238,255):
                self.assertEqual(result["S"],direct(vertices,arcs))
            self.assertLessEqual(local,result["S"])

    def test_long_cycle(self):
        w={(i,(i+1)%8):5*i+3 for i in range(8)}
        self.assertEqual(exact.four_bound(exact.matrix(8,w),range(8),1),0)
        val,order=exact.solve(8,w)
        self.assertEqual(val,3)
        exact.prove(8,w,val,order)

    def test_bad_witness_and_incomplete_input(self):
        w={(0,1):2,(1,2):3,(2,0):6}
        # This order pays for a real violation but its cost is not minimal.
        with self.assertRaises(ArithmeticError):
            exact.prove(3,w,6,[0,1,2])
        with self.assertRaises(ValueError):
            exact.prove(3,w,1,[1,1,2])
        with self.assertRaises(ValueError):
            exact.solve(2,{(0,1):0})
        with self.assertRaises(ValueError):
            exact.solve(2,{(1,1):4})
        with self.assertRaises(ValueError):
            exact.solve(2,{(1,0):4,(0,1):1})
        with self.assertRaises(ValueError):
            counts.census(2,[(0,0)]*2,[(0,1)])

    def test_projections(self):
        g=random.Random(424)
        for n in range(3,8):
            for _ in range(5):
                edges=[(i,j) for i,j in product(range(n),repeat=2) if i==j or g.random()<.52]
                if len(edges)==n*n:
                    edges.remove((1,0))
                targets=sorted(set(product(range(n),repeat=2))-set(edges))
                ref=[{edges.index(p) for p in enumerate(order)}
                     for order in permutations(range(n)) if set(enumerate(order))<=set(edges)]
                a,items=counts.census(n,edges,targets)
                self.assertEqual((a,items),counts.census(n,edges,targets,True))
                self.assertEqual(a,len(ref))
                for (i,j),v in items.items():
                    self.assertEqual(v,sum({i,j}<=x for x in ref))

    def test_larger_cycle_cover(self):
        groups=(range(0,3),range(3,6),range(6,9),range(9,12))
        w={(x,y):103 for j in range(4) for x,y in product(groups[j],groups[(j+1)%4])}
        optimum,order=exact.solve(12,w)
        self.assertEqual(optimum,9*103)
        exact.prove(12,w,optimum,order)

    def test_equality_examples(self):
        for d,e in product(range(2,6),repeat=2):
            h=(d-1)*(e-1)
            N=d*e*h
            groups=(range(d),range(2*d,2*d+e),range(d,2*d),range(2*d+e,2*d+2*e))
            for missing in (0,1):
                w={(x,y):h for i,g in enumerate(groups) for f in (groups[(i+1)%4],)
                   for x,y in product(g,f) if not (missing and x==g[0] and y==f[0])}
                answer,order=exact.solve(2*(d+e),w)
                exact.prove(2*(d+e),w,answer,order)
                self.assertEqual(sum(w.values()),4*(d*e-missing)*h)
                self.assertEqual(answer,(d*e-missing)*h)
                local=sum(not missing or 0 not in (x,y) or 0 not in (a,b)
                          for (x,y),(a,b) in product(permutations(range(d),2),
                                                       permutations(range(e),2)))
                self.assertEqual(local,(d*e-4*missing)*h)
                self.assertEqual(4*(answer-local),3*(N-local))

    def test_prescribed_donors(self):
        k=(42,317,1,"demo")
        block=(2,4,11,10,14,19)
        data={(42,317,arm,"demo"):[23]*(115**2) for arm in ("left","right")}
        a,b=data.values()
        a[3*115+9]=14
        b[3*115+9]=19
        for mode in ("paired","strict"):
            gate=run.scalar_test(k,data,block,mode)
            self.assertTrue(gate(True,3,9))
            self.assertFalse(gate(False,3,9))
            self.assertFalse(gate(True,9,3))
        a[116*9]=19
        self.assertTrue(run.scalar_test(k,data,block,"strict")(True,3,9))
        b[116*3]=19
        self.assertFalse(run.scalar_test(k,data,block,"strict")(True,3,9))
        self.assertTrue(run.scalar_test(k,data,block,"paired")(True,3,9))


if __name__=="__main__":
    unittest.main()
