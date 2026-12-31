"""Regression and exhaustive cases for SAMEORDER profile reproduction."""
from itertools import permutations,product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import profile_order as calc
import profile_proof as lower
import sameorder_exact as earlier


def check(n,arcs,both=True):
    brute=min((sum(w for (x,y),w in arcs.items() if p.index(x)>p.index(y)),p)
              for p in permutations(range(n)))
    score=brute[0]
    for flip in (True,False):
        total,witness,_=calc.optimize(n,arcs,alternate=flip)
        assert total==score
        assert len(set(witness))==n==len(witness)
        lower.prove(n,arcs,total,witness)
    if both:
        assert earlier.solve(n,arcs)[0]==score
        earlier.prove(n,arcs,score,brute[1])
    bad=brute[1][::-1]
    amount=calc.price(bad,arcs)
    if amount>score:
        try:
            lower.prove(n,arcs,amount,bad)
        except ArithmeticError:
            pass
        else:
            raise AssertionError("accepted a suboptimal order")


class ProfileChecks(unittest.TestCase):
    def test_tiny(self):
        rng=random.Random(1001)
        for n in range(1,9):
            for _ in range(12):
                arcs={(i,j) if rng.random()<.5 else (j,i):rng.randint(1,30)
                      for i in range(n//2) for j in range(n//2,n) if rng.random()<.91}
                check(n,arcs)

    def test_packing(self):
        rng=random.Random(470)
        for k in (1,2,4,7):
            for bits in (1,7,62,127):
                lim=2**bits
                op=lower.Codes(k,k*lim+1)
                for _ in range(70):
                    p=[rng.randrange(lim)for j in range(k)]
                    q=[rng.randrange(lim)for j in range(k)]
                    x,y=op.pack(p),op.pack(q)
                    self.assertEqual(op.total(x),sum(p))
                    self.assertEqual(op.at_least(x,y),all(a>=b for a,b in zip(p,q)))
                    self.assertEqual(op.envelope(x,y),op.pack(list(map(max,p,q))))

    def test_binary_patterns(self):
        for flags in product(range(3),repeat=6):
            arcs={}
            for (i,j),v in zip(product(range(2),range(2,5)),flags):
                if v:
                    arcs[(i,j) if v==1 else (j,i)]=int((i*3+j)%4+1)
            check(5,arcs)

    def test_weights(self):
        for scale in (1,2**80):
            arcs={(i,(i+1)%4):scale for i in range(4)}
            check(6,arcs)
            arcs[3,0]+=3
            arcs[1,4]=arcs[5,3]=scale
            check(6,arcs)
            # Every represented state can have more than one neighbor.
            check(4,{(i,j):scale*2+i+j for i in range(4)
                     for j in range(4) if (i-j)%2},False)

    def test_witness(self):
        arcs={(0,1):3,(1,2):4,(2,3):1,(3,0):2}
        with self.assertRaises(ValueError):
            lower.prove(4,arcs,0,(0,1,2,3))
        with self.assertRaises(ValueError):
            lower.prove(4,arcs,1,(1,1,1,1))
        with self.assertRaises(ArithmeticError):
            lower.prove(4,arcs,2,(0,1,2,3))
        lower.prove(4,arcs,1,(3,0,1,2))

    def test_two_components(self):
        check(8,{(u+v,u+(v+1)%4):1+u for u in (0,4) for v in range(4)})


if __name__=="__main__":
    unittest.main()
