"""No rival token may appear as an extra observation."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import sys
import tempfile
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_rivals as b
from book_stream import Edition,read_rivals,digest,train_cost,token_cost

class Toy:
    """Injective byte codec for tests without private corpora."""
    def encode_batch(self,lines):
        from types import SimpleNamespace
        return [SimpleNamespace(ids=list(s.encode())) for s in lines]


class RivalTest(unittest.TestCase):
    def test_complete(self):
        r=Random(7212)
        for kind in ("sum","balance","give","earlier","owner","role","edit","signal","intent"):
            for i in range(75):
                a,c=b.pair(r,kind)
                left,right=b.tagged(Toy(),[(a,c)])
                first,second=(next(index for index,k in enumerate(row[2]) if k) for row in (left,right))
                self.assertEqual(left[2][first],right[1][second]-b.ANSWER)
                self.assertEqual(right[2][second],left[1][first]-b.ANSWER)
                self.assertNotEqual(left[2][first],right[2][second])
        a=[("user","tea"),("assistant","tea")]
        c=[("user","teapot"),("assistant","teapot")]
        (v,tags,foil),(v2,t2,f2)=b.tagged(Toy(),[(a,c)])
        self.assertTrue(b.END in f2)
        self.assertEqual(foil[-1],ord("p")+8)
        self.assertFalse(any(next(b.tagged(Toy(),[(c,)]))[2]))

    def test_auxiliary(self):
        g=torch.Generator().manual_seed(1688)
        x=torch.randn((3,5,24),generator=g,requires_grad=True)
        y=torch.randint(8,23,(3,5),generator=g)+32768
        t=torch.zeros((2,5),dtype=torch.int32)
        t[1,1]=23
        t[0,2]=23
        ce=token_cost(x,y)
        v=train_cost(x,y,answers=True)
        compare=lambda name:train_cost(x,y,None,True,False,t,name)
        self.assertTrue(torch.equal(v,compare("anvil")))
        w=(ce[1,2]+ce[2,1])*.075
        torch.testing.assert_close(v+w,compare("wick"))
        def gap(i,j):
            return torch.nn.functional.softplus(2-x[i,j,y[i,j]-32768]+x[i,j,23])
        torch.testing.assert_close(v+.075*(gap(1,2)+gap(2,1)),compare("rival"))
        grad,=torch.autograd.grad(compare("rival")-v,x)
        self.assertEqual(grad.count_nonzero().item(),4)
        self.assertLess(grad[1,2,y[1,2]-32768],0)
        self.assertGreater(grad[1,2,23],0)
        t.zero_()
        self.assertTrue(torch.equal(compare("rival"),v))

    def test_offset(self):
        e=Edition.__new__(Edition)
        e.device="cpu"
        e.series=[(torch.arange(7,dtype=torch.int32),torch.tensor([[0],[4]]))]
        e.rivals=torch.arange(7,dtype=torch.int32)+15
        for i in range(4):
            original=e.batch(i,4)
            torch.testing.assert_close(original[:,1:]+15,e.competitors(i,4))
            e.rivals.fill_(0)
            self.assertTrue(torch.equal(original,e.batch(i,4)))
            e.rivals=torch.arange(7,dtype=torch.int32)+15

    def test_validate(self):
        with tempfile.TemporaryDirectory() as folder:
            doc=[0,1,88,3,2,32777,32771,1,89,3,2,32778,32771]
            paired=np.asarray(doc*10,dtype="<u2")
            root=Path(folder)
            tag=root/"rivals_003.u16"
            def run(site,opposite):
                q=np.zeros_like(paired)
                q[11::13][:7]=23
                q[11]=0
                q[site]=opposite
                q.tofile(tag)
                m=dict(name=tag.stem,alphabet="test",tokens=len(q),sha256=digest(tag),documents=10,
                       stats=dict(labels=1,marked=7))
                tag.with_suffix(".json").write_text(json.dumps(m))
                return read_rivals(root,0,"test",paired)
            self.assertEqual(np.count_nonzero(run(11,23)[0]),7)
            for i,j in [(2,23),(0,23),(5,23),(11,1),(11,10),(11,4096),(25,23)]:
                with self.assertRaises(ValueError):
                    run(i,j)


if __name__=="__main__":
    unittest.main()
