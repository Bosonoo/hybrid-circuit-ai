"""State, update and split invariants for the optical interference experiment."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from analog import Analog,different
import keep_world as world
import twin


class Personal(unittest.TestCase):
    def setUp(self):
        gen=torch.Generator().manual_seed(155)
        x=torch.randn(44,48,generator=gen)
        self.k=twin.contacts(x)
        self.light=torch.rand(44,3,generator=gen)
        self.y=torch.ones(1,1,dtype=torch.bool)
        self.n=~self.y

    def apply(self,c,w,j):
        return c.acquire(w,self.k[j:j+1],self.light[j:j+1],self.y,self.n)

    def test_capacity(self):
        for size in (16,40):
            c=Analog(size)
            w=c.empty(self.k[:1])
            self.assertEqual(w.numel(),2160)
            for j in range(size):
                w=self.apply(c,w,j)
            found,rgb,_,_=c.many(w,self.k[None])
            self.assertTrue(found[0,:size].all())
            self.assertFalse(found[0,size:].any())
            self.assertTrue(torch.equal(rgb[0,:size],self.light[:size]))
            lose=self.apply(c,w,size)
            self.assertFalse(c.match(lose,self.k[:1])[0].item())
            self.assertTrue(c.match(lose,self.k[1:2])[0].item())
            direct=c.acquire(w,self.k[:1],self.light[-1:],self.y,self.n)
            self.assertTrue(torch.equal(c.response(direct,self.k[:1])[1],self.light[-1:]))
            self.assertTrue(torch.equal(c.response(direct,self.k[1:2])[1],self.light[1:2]))

    def test_refresh(self):
        for c in (Analog(16),Analog(40),twin.Twin()):
            w=c.empty(self.k[:1])
            for j in range(c.n):
                w=self.apply(c,w,j)
            lit=c.acquire(w,self.k[:1],self.light[-1:],self.n,self.y)
            content,usage=different(c,w,lit)
            self.assertFalse(content.item())
            self.assertTrue(usage.item())
            muted=c.acquire(w,self.k[:1],self.light[-1:],self.n,self.n)
            self.assertTrue(torch.equal(w,muted))
            after=self.apply(c,lit,c.n)
            self.assertTrue(c.match(after,self.k[:1])[0].item())
            self.assertFalse(c.match(after,self.k[1:2])[0].item())

    def test_split(self):
        for mode,origins in world.ORIGINS.items():
            for origin in origins:
                n=8 if mode=="check" else 32
                cases=world.layout(origin,n)
                request=cases["requests"]
                self.assertEqual(request[:n],request[n:2*n])
                self.assertEqual(request[:n],request[3*n:])
                self.assertLessEqual(max(map(len,request)),47)
                pages=list(world.present(cases,n,origin))
                self.assertEqual(len(pages),35)
                self.assertEqual(sum(sum(p[3]) for p in pages),n*(35*4-2))
                self.assertTrue(all(all(p[3]) for p in pages[3:]))
                self.assertEqual(len(set(x for line in cases["vocab"] for x in line)),34*n)


if __name__=="__main__":
    unittest.main()
