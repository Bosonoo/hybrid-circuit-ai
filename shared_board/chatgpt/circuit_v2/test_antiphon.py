"""ANTIPHON. Auxiliary indices, immutable training inputs and the ordinary reader."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from antiphon_fit import cases,torch,extra,data,setup
from seesaw_cell import create
import antiphon_run


class Auxiliary(unittest.TestCase):
    def test_course(self):
        for i in (1,2,3):
            a=cases.audit(i)
            self.assertEqual(a["old"],0)
            self.assertEqual(cases.pin(a),data.STAMP[i-1])
            self.assertEqual(len(cases.plain()),32)

    def test_alignment(self):
        for i,k in ((1,0),(2,42),(3,127)):
            plan=cases.lesson(i,k)
            for n,(src,cols,line_,y)in enumerate(plan):
                title,frames,live,other,order,_=cases.prior.schedule(i)[k][src%8//2]
                original,yes=cases.prior.batch(i,k)[src]
                first=(n<16)==bool(order)
                quote=original.split('"')[1 if first else 3].rstrip('.,')
                self.assertEqual(line_,cases.ask(title,quote))
                self.assertEqual(y,yes^int(n>=16 and src>=8))
                self.assertEqual(cases.words(line_),tuple(cases.words(original)[j]for j in cols))

    def test_views(self):
        torch.manual_seed(81)
        x=torch.randn(16,52,136)
        x[:,:,39]=0.
        valid=torch.ones(16,52,dtype=torch.bool)
        small=torch.randn(32,32,136)
        small[:,:,39]=0.
        p=cases.lesson(1,0)
        mask=torch.arange(32)[None,:]<torch.tensor([len(q[1])for q in p])[:,None]
        small=small*mask[:,:,None]
        original=(x.clone(),valid.clone(),small.clone(),mask.clone())
        index=torch.arange(32)
        m=create(1,"middlecov")
        checksum=[]
        for arm in cases.TRAIN:
            (obs,_,v),y=extra(1,0,arm,(x,valid),(small,mask,index))
            self.assertEqual(y.tolist(),[0,1]*16)
            self.assertEqual(tuple(obs.shape),(32,52,136))
            for j,(src,cols,_,_)in enumerate(p):
                expected={"repeat":x[j%16],"slice":x[src,list(cols)],"alone":small[j,mask[j]]}[arm]
                self.assertTrue(torch.equal(obs[j,v[j]],expected))
            checksum.append(data.fingerprint((obs,v)))
            scores=m((obs,None,v))[0]
            loss=torch.nn.functional.nll_loss(scores,y)
            m.zero_grad(set_to_none=True)
            loss.backward()
            self.assertTrue(m.intent.weight.grad.isfinite().all())
            self.assertGreater(float(m.intent.weight.grad.abs().sum()),0)
        self.assertEqual(len(set(checksum)),3)
        self.assertEqual(data.fingerprint(original),data.fingerprint((x,valid,small,mask)))

    def test_reject_other(self):
        with self.assertRaises(AssertionError):
            cases.scope.prompts("new")


if __name__=="__main__":
    setup()
    unittest.main()
