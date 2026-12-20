import math
import unittest
import torch
from torch.nn import functional as F
from nickname_cell import axis,section,shift,settle,interaction
from nickname_world import groups,truth,words,deck,STAGES


class NicknameTest(unittest.TestCase):
    def test_deck_and_sides(self):
        self.assertEqual(deck(),"9ed2305bdcade998ac3636fbbe053148fbb6b524bbdfb04ac0a12e7f1062c4aa")
        people=set()
        terms=set()
        for d in groups():
            names=d["aliases"]
            people.update(d["people"])
            terms.update(names)
            self.assertEqual(d["label"]=="close",len({x[:2] for x in names})==1)
            self.assertEqual(sorted(d["asks"]),list(range(5)))
            self.assertTrue(all(a!=b for a,b in zip(d["original"],d["later"])))
            for k in range(5):
                self.assertIn(names[k//2],words(d,k))
                self.assertEqual(truth(d,"first",k),truth(d,"sham",k))
                self.assertEqual(truth(d,"first",k)==truth(d,"change",k),k==4)
        self.assertEqual((len(people),len(terms)),(120,72))

    def test_independent_direction(self):
        with torch.random.fork_rng():
            torch.manual_seed(42)
            class Eye(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.timing=torch.nn.Linear(2,8)
            eye=Eye()
            n=axis(eye)
            m=torch.randn(2,64,96)
            target=torch.randn(2,8,96)
            after=shift(m,n,target-section(m,n))
            self.assertTrue(torch.allclose(section(after,n),target,atol=2e-6,rtol=0))
            for tick in ([1.,0.],[.05,.95]):
                r=F.normalize(F.softplus(eye.timing(torch.tensor(tick))),dim=0)
                self.assertLess(float((section(after,r)-section(m,r)).abs().max().detach()),2e-6)

    def test_similar_spelling_slow_mode(self):
        # Three names with two letters shared, one letter independent.
        ids=torch.tensor([[0,1,2],[0,1,3],[0,1,4]])
        x=F.one_hot(ids,32).float().flatten(1)/math.sqrt(3.)
        eye=torch.eye(8)[:3]
        zero=torch.zeros(8,96)
        first=settle(zero,x,eye,4)
        old=first.clone()
        errs=[]
        for k in (1,4,16):
            later=settle(first,x,eye[[1,0,2]],k)
            errs.append((later@x.T-eye[[1,0,2]].T).abs().max().item())
        self.assertTrue(errs[0]>errs[1]>errs[2])
        self.assertTrue(torch.equal(first,old))
        names=torch.cat((ids+1,torch.zeros(1,3,dtype=torch.int64)),dim=0)
        current,weights=interaction(later[None],names[None])
        self.assertEqual(weights[0,-1].item(),0.)
        self.assertTrue(torch.isfinite(current).all())
        self.assertTrue(torch.allclose(weights.sum(),torch.ones(())))

    def test_disjoint_codes_one_iteration(self):
        x=F.one_hot(torch.arange(9).reshape(3,3),32).float().flatten(1)/math.sqrt(3.)
        target=torch.eye(8)[[2,1,0]]
        link=settle(torch.zeros(8,96),x,target,1)
        self.assertTrue(torch.allclose(link@x.T,target.T,atol=1e-6,rtol=0))
