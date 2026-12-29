"""TACK fixture checks. No imported policy sees a training target as an input."""
from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tack_cases as c
from tack_fit import STAMP,torch,cell,both,setup


class Paired(unittest.TestCase):
    def test_course(self):
        for i in (1,2,3):
            r=c.audit(i)
            self.assertEqual(c.pin(r),STAMP[i-1])
            self.assertEqual(r["words"]["parallel"],r["words"]["cross"])
            self.assertGreater(r["distinct"]["parallel"],3000)
            for group in c.practice(i):
                for a in c.TRAIN:
                    self.assertEqual([x[1]for x in group[a]],[2,3,1,0]*8)

    def test_cross(self):
        x=c.practice(1)[5]
        q=x["cross"][0]
        wrong=dict(x,cross=[(q[0]+" Again.",*q[1:]),*x["cross"][1:]])
        with self.assertRaises(AssertionError):c.verify(wrong)
        for p in c.PANELS:
            for n in range(24):
                panel=c.block(1,n,p)
                self.assertEqual([x[1]for x in panel],[2,1,3,1,2,1,3,1])
                for j in range(0,8,2):
                    current,y,pos=panel[j]
                    self.assertTrue(panel[j+1][0].startswith(current+" "))
                    self.assertEqual(c.WORD.findall(current.lower())[pos],c.trace.key(1)[2*n]["words"][0])
                    self.assertEqual(pos,panel[j^2][2])
                    self.assertNotEqual(c.label(current,y),c.label(current,5-y))

    def test_lesson(self):
        torch.manual_seed(1291)
        m=cell.Decide().train()
        obs=(torch.randn(8,20,136),None,torch.ones(8,20,dtype=torch.bool))
        y=torch.tensor([2,3,1,0]*2)
        xy=torch.tensor([2,8,-1,-1]*2)
        batch=(obs,y,xy,xy)
        recorded=[]
        def extract(_,a,q):
            recorded.append(tuple(t.detach().clone()for t in q))
        h=m.register_forward_hook(extract)
        loss,r=both(m,batch,(obs,y.new_tensor([3,2,0,1]*2),xy+2*(y>=2),xy))
        h.remove()
        self.assertTrue(all(torch.equal(u,v)for u,v in zip(*recorded)))
        self.assertTrue(loss.isfinite())
        loss.backward()
        for layer in (m.local,m.select,m.intent,m.kind,m.at):
            self.assertTrue(layer.weight.grad.isfinite().all()and layer.weight.grad.norm()>0)
        self.assertEqual(sum(p.numel()for p in m.parameters()),7047)


if __name__=="__main__":
    setup()
    unittest.main()
