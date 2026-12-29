import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import treble_cell as cell
from treble_cell import torch,Reader,Response
from treble_cases import TRAIN,practice,labels
from loom_cell import Surface


def examples():
    records=[Surface.parse(q)for q,y in practice(1,0,1)]
    n=max(map(len,records))+4
    x=torch.randn(16,n,136)
    v=torch.zeros(16,n,dtype=torch.bool)
    for j,items in enumerate(records):
        x[j,:len(items),32:39]=torch.tensor([k[1] for k in items])
        v[j,:len(items)]=True
    return (x,None,v)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(72271)
        self.obs=examples()
        self.baseline=Response(True)

    def test_zero(self):
        before=self.baseline(self.obs)
        for name in TRAIN:
            z=Reader(self.baseline,name)
            self.assertTrue(all(torch.equal(a,b)for a,b in zip(before,z(self.obs))))
            loss=-z(self.obs)[0][range(16),[0,1]*8].mean()
            loss.backward()
            self.assertTrue(z.extra.grad.norm()>0 and z.extra.grad.isfinite().all())
            torch.optim.Adam(z.parameters(),lr=.001).step()
            self.assertFalse(torch.equal(z(self.obs)[0],z(self.obs,True)[0]))

    def test_spread(self):
        raw=torch.tensor([[1.,3.,0.,2.,0.,76.]],requires_grad=True)
        index=torch.tensor([[0,0,1,2,2,2]])
        valid=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool)
        z=cell.spread(raw,index,valid)
        self.assertTrue(torch.allclose(z,torch.tensor([[4.,4.,0.,2.,2.,0.]])/2**.5))
        z[0,4].backward()
        self.assertTrue(torch.allclose(raw.grad,torch.tensor([[0.,0.,0.,1.,1.,0.]])/2**.5))

    def test_padding(self):
        x,_,v=self.obs
        for arm in TRAIN:
            m=Reader(self.baseline,arm)
            m.extra.data.uniform_(-.25,.25)
            base=m(self.obs)
            other=m((x.masked_fill(~v[:,:,None],151.),None,v))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(base,other)))
            y=m((x.flip(0),None,v.flip(0)))
            self.assertTrue(all(torch.allclose(a,b.flip(0),rtol=0.,atol=1.e-6) for a,b in zip(base,y)))
            self.assertTrue(torch.allclose(base[0].exp().sum(1),torch.ones(16)))

    def test_teaching(self):
        x,_,v=self.obs
        m=Reader(self.baseline,"source")
        roles=torch.tensor(labels(1,0,1))
        a,b=m.assist(self.obs,roles)
        self.assertEqual(b,0)
        a.backward()
        first=m.extra.grad.clone()
        self.assertGreater(first.norm(),0)
        m.zero_grad(set_to_none=True)
        m.assist(self.obs,3-roles)[0].backward()
        self.assertTrue(torch.allclose(first,-m.extra.grad))
        r=cell.spans(x,v,"within")
        self.assertTrue(((r.max(1).values==2)).all())
        good=1.*(r==roles[:,None])
        self.assertEqual(cell.teaching(good,r,v,roles)[1],16)
        self.assertEqual(cell.teaching(good,r,v,3-roles)[1],0)


if __name__=="__main__":unittest.main()
