"""TILTEDGE. Independent graph and arithmetic regressions."""
from fractions import Fraction as F
from itertools import combinations, product
from math import prod, comb
from pathlib import Path
from unittest import TestCase, main
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tiltedge as e


class EdgeTests(TestCase):
    def test_crossing(self):
        for n in range(4,401):
            one,two,tri=e.constants(n)
            self.assertEqual(one,tuple(v*2 for v in two))
            self.assertTrue(two[0]>tri[1] if n<20 else two[1]<tri[0])
            self.assertLess(tri[1],one[0])
        self.assertEqual(e.constants(4),((6,6),(3,3),(2,2)))
        self.assertEqual(e.constants(6)[2],(5,5))

    def test_triangle_and_near_single(self):
        for n in (4,6,19,20,40):
            row=e.sequence(n,64,False)
            self.assertGreater(row["share_lo"],960000)
            self.assertLessEqual(row["share_hi"],1000000)
            self.assertEqual(row,e.sequence(n,64,True))
            graph=tuple(sorted(((0,comb(n-3,2)),(1,(n-3)*3),(2,3))))
            lo,hi=e.interval(tuple(r for r in graph if r[1]),1,60)
            a,b=e.constants(n)[2]
            self.assertTrue(lo<=b and hi>=a)

    def test_graph_bound_at_individual_tilts(self):
        # Every distinct weak order from four powers, including stars.
        stars=0
        for q in range(4,10):
            for exp in e.combinations_with_replacement((-2,-1,0,1,2),q):
                arr=[F(2)**j for j in exp]
                x=arr[-1]
                for incl in (0,1):
                    pairs=list(combinations(range(q),2))
                    qualify=[(i,j) for i,j in pairs
                             if (arr[i]*arr[j]>=1 if incl else arr[i]*arr[j]>1)]
                    m=len(qualify)
                    if not 0<m<q:
                        continue
                    Z=sum(arr[i]*arr[j] for i,j in pairs)
                    W=sum(arr[i]*arr[j] for i,j in qualify)
                    if m<=2:
                        L=W-m+1
                        self.assertLessEqual(L,x*x)
                        self.assertLessEqual(Z,L+2*(q-2)+comb(q-2,2)/L)
                    else:
                        s=len({i for pair in qualify for i in pair})
                        stars+=int(s==m+1)
                        self.assertLessEqual(s,m+1)
                        self.assertLessEqual(Z,m*x*x+comb(q,2)-m+comb(q-m,2)*(1/(x*x)-1))
        self.assertGreater(stars,0)

    def test_root_and_polynomial(self):
        for l in range(2,33):
            for k in (2,3,5,14):
                a,b=e.analytic(k,l)
                v=F(1,l*(k-1))
                self.assertLessEqual(b*b,(1+2*l*v+comb(l,2)*v**2)**k/v**2+F(1,10**14))
                self.assertLess(b,k*l*F(k,k-1)**(k-1))
                self.assertLess(b-a,F(1,10**18))
                if k==2:
                    c,d=e.constants(l+2)[0]
                    self.assertLessEqual(a,d)
                    self.assertGreaterEqual(b,c)

    def test_graph_list(self):
        for k,l in product(range(2,5),repeat=2):
            v,E=e.setup(k,l)
            direct=list(map(set,combinations(range(k+l),k)))
            self.assertEqual(v,[sum(2**i for i in t) for t in direct])
            for i,neighbors in enumerate(E):
                self.assertEqual([j for j in range(len(v)) if neighbors>>j&1],
                                 [j for j,y in enumerate(direct) if len(y-direct[i])==1])
            self.assertEqual(list(e.draws(k,l,len(v),False))[:-1][:128],
                             list(e.draws(k,l,len(v),True))[:128][::-1])

    def test_mass_and_link_count(self):
        for k,l in product(range(2,5),repeat=2):
            faces=list(map(frozenset,combinations(range(k+l),k)))
            weights={a:prod(i+1 for i in a) for a in faces}
            for i in (0,1,4,10):
                group=set(faces[0::i+2])
                def boundary(edges):
                    return sum(weights[v] for v in edges-group for w in edges&group if len(v-w)==1)
                total=boundary(set(faces))
                inside=sum(weights[v] for v in group)
                S=sum(boundary({v for v in faces if set(t)<=v})
                      for t in combinations(range(k+l),k-2))
                self.assertEqual(S,(k-1)*total)
                res=e.signs(k,l,inside,sum(weights.values()),total)
                self.assertIn(res[0],(0,1))
        self.assertEqual(e.signs(2,6,4,4+24+15,24)[0],1)

    def test_tiny_exact(self):
        table=e.layer(2,2,False,True)
        self.assertEqual([r["trials"] for r in table],[63,63,63])
        self.assertEqual([r["ties"] for r in table],[7,1,1])
        self.assertEqual(table,e.layer(2,2,True,True)[::-1])


if __name__=="__main__":
    main()
