"""Verify the identical-word contrasts, goal isolation and the trainable subset."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import handover_fit as f
from handover_fit import cases as c,torch,pin,cell


class Handover(unittest.TestCase):
    def test_material(self):
        for i,key in enumerate(f.STAMP,1):
            a=c.audit(i)
            self.assertEqual(pin(a),key)
            self.assertEqual(a["unique"],4096)
            for packet in c.practice(i):
                self.assertEqual([q[1]for q in packet],[2,3,1,0]*8)
            for p in c.PANELS:
                for j in range(24):
                    group=c.block(i,j,p)
                    self.assertEqual([q[1]for q in group],[0,1,2,1,0,1,3,1]*2)
                    for k in range(0,16,2):
                        self.assertEqual(c.bag(group[k]),c.bag(group[0]))
                        self.assertTrue(group[k+1][0].startswith(group[k][0]+" "))
                        if k%4==2:
                            text,y,l=group[k]
                            self.assertEqual(c.WORD.findall(text)[l],c.trace.key(i)[2*j]["words"][0])
                            self.assertNotEqual(c.label(text,y),c.label(text,5-y))

    def test_learning(self):
        torch.manual_seed(291224)
        mask=torch.arange(20)[None,:]<torch.arange(10,18)[:,None]
        obs=(torch.randn(8,20,136),None,mask)
        goal=torch.tensor([2,3,1,0]*2)
        site=torch.tensor([2,8,-1,-1]*2)
        for a in c.TRAIN:
            m=cell.Decide()
            params=f.configure(m,a)
            opt=torch.optim.Adam(params,lr=f.LR,foreach=False)
            fixed=f.frozen(m)
            before=m(obs)
            loss,_=f.both(m,(obs,goal,site,site),(obs,goal,site,site))
            bad,_=cell.lesson(m,(obs,goal.roll(4),site,site.roll(4)))
            self.assertEqual(float(loss.detach()),float(bad.detach()))
            swapped,_=cell.lesson(m,(obs,goal.roll(1),site.roll(1),site.roll(1)))
            self.assertNotEqual(float(loss.detach()),float(swapped.detach()))
            self.assertTrue(all(torch.equal(z,y)for z,y in zip(before,m(obs))))
            loss.backward()
            self.assertTrue(all(z.grad is not None and z.grad.isfinite().all()for z in params))
            self.assertGreater(m.intent.weight.grad.norm().item(),0.)
            opt.step()
            after=m(obs)
            self.assertFalse(torch.equal(before[0],after[0]))
            keep=a in ("paired","restricted")
            self.assertEqual(f.frozen(m)==fixed,keep)
            if keep:
                self.assertTrue(torch.equal(before[1],after[1])and torch.equal(before[2],after[2]))
                self.assertTrue(torch.allclose(before[0].diff(dim=1)[:,-1],after[0].diff(dim=1)[:,-1],rtol=0.,atol=1.e-5))


if __name__=="__main__":
    f.setup()
    unittest.main()
