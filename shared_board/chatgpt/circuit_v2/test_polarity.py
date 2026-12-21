import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from types import SimpleNamespace
from polarity_cell import contacts,Polarity,LIMIT
from polarity_cases import paired,canonical,schedule
from polarity_measure import measure
from verb_cases import forms


class Tests(unittest.TestCase):
    def test_wires(self):
        signs=torch.tensor([[[9,8,3,0],[12,9,3,0]]])
        digits=contacts(SimpleNamespace(pieces=signs))
        assert digits.shape==(1,LIMIT)
        self.assertEqual(digits[0,:5].tolist(),[9,8,12,9,0])
        with self.assertRaises(ValueError):
            contacts(SimpleNamespace(pieces=torch.full((1,6,12),8)))

    def test_reverse(self):
        signs=torch.tensor([[[9,8,3,0],[12,9,3,0]],[[12,9,3,0],[9,8,3,0]]])
        digits=contacts(SimpleNamespace(pieces=signs))
        for k in ("sorted","ordered","shuffled","gru"):
            torch.manual_seed(789)
            m=Polarity(k)
            p=m(digits)
            self.assertEqual(torch.equal(p[0],p[1]),k=="sorted")
            if k!="gru":
                self.assertTrue(torch.allclose(p,m.serial(digits),atol=1e-6))
            p.sum().backward()
            self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all() for q in m.parameters()))
            self.assertTrue(m.wires.weight.grad[8:].abs().max()>0)

    def test_identity(self):
        torch.manual_seed(113)
        m=Polarity("ordered")
        x=torch.randint(8,128,(4,64))
        x[1,8:]=0
        x[3]=0
        p=m(x)
        y=m.serial(x)
        self.assertTrue(torch.allclose(p,y,atol=1.e-6))
        a=torch.autograd.grad(p.sum(),m.parameters())
        b=torch.autograd.grad(y.sum(),m.parameters())
        for u,v in zip(a,b,strict=True):
            self.assertTrue(torch.allclose(u,v,atol=3.e-6))

    def test_contrasts(self):
        rows=paired()
        self.assertEqual(len(rows),3072)
        for j in range(0,len(rows),2):
            a,b=rows[j:j+2]
            self.assertEqual(sorted(canonical(a[0])),sorted(canonical(b[0])))
            self.assertTrue(a[1]==b[1] and a[2]==1-b[2])
        for i in (1,2,3):
            ids=schedule(i)
            self.assertEqual(len(ids),81920)
            for j in range(10):
                self.assertEqual(sorted(ids[j*8192:(j+1)*8192]),list(range(8192)))

    def test_labels_are_external(self):
        old=forms()
        q={a[-1]:[0.,0.] for a in old}
        q.update(A=[0.,1.],B=[0.,-1.])
        r=measure(q,{"same":(0,[("A","B")]),"changed":(1,[("A","B")])},
                  old,"ordered",0.,len(q),20)
        self.assertEqual([v["both"] for v in r["panels"]],[0,1])


if __name__=="__main__":
    unittest.main()
