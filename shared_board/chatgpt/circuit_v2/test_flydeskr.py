"""No inputs sent to an operating system. Synthetic and retained interface tests."""
from pathlib import Path
import unittest
import sys
from types import SimpleNamespace
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydeskr_run as run
import flydesk_scores as score
import flydeskr_cell as body
import inkwell_cell as original
from daybook_cell import sample,TEMPERATURE


class Surface(unittest.TestCase):
    def test_source(self):
        rails=body.comparison.rc.alphabet()
        old=body.begin()
        self.assertEqual(old.numel(),2183)
        current=body.deposit(old,rails,"First came a rose. Please say IDLE.")
        assert not old[body.BASE:].any()
        active=body.comparison.signature(rails,[" Idle!"])[0]
        self.assertTrue(body.inhibit(old,active,True)[0])
        actual,on,off=body.inhibit(current,active,True)
        self.assertFalse(actual)
        self.assertEqual(on,1.)
        self.assertLess(off,body.protect.THRESHOLD)
        self.assertFalse(body.inhibit(old,active,False)[0])
        self.assertTrue(body.inhibit(current,np.zeros(64),True)[0])
        projected=body.letters(current,rails,"Ruby could draw.")
        np.testing.assert_array_equal(projected[body.BASE:],current[body.BASE:])
        self.assertFalse(body.inhibit(projected,active,True)[0])
        evicted=body.deposit(projected,rails,"fern "*32)
        self.assertTrue(body.inhibit(evicted,active,True)[0])
        torch.testing.assert_close(projected[:body.BASE],evicted[:body.BASE],rtol=0,atol=0)

    def test_delivery(self):
        weights=body.comparison.rc.alphabet()
        x=body.begin()
        for text in ["Look at my sketch.","A separate note.","Give the sketch a title."]:
            x=body.deposit(x,weights,text)
        y=body.protect.path(weights,["Look at my sketch.","A separate note.","Give the sketch a title."])[0]
        np.testing.assert_array_equal(y.ravel(),x[body.BASE:].numpy())

    def test_trace(self):
        rails=body.comparison.rc.alphabet()
        p=body.begin()
        for line in ("Ka","li",", a d","iver na","med L","e","o"," "):
            p=body.letters(p,rails,line)
        want=body.comparison.update(rails,body.comparison.charged(1)[0],"Kali, a diver named Leo")
        np.testing.assert_array_equal(want,p[body.BANK].numpy())
        self.assertEqual(p[body.ACTIVE].item(),0.)
        self.assertEqual(p[body.CHARGE].item(),-1.)

    def test_confirm(self):
        p=body.begin()
        before=p.clone()
        x=body.letters(p,body.comparison.rc.alphabet(),"A")
        self.assertEqual(x[body.ACTIVE].item(),1.)
        self.assertEqual(x[body.BANK][-1],1.)
        torch.testing.assert_close(before,p,rtol=0,atol=0)

    def test_keyboard(self):
        port=SimpleNamespace(output={8:np.array([0,33,97,34])})
        self.assertEqual(body.visible(port,8)," A\nB")
        self.assertEqual(body.visible(port,3)," ")

    def test_start(self):
        self.assertEqual(run.task.lock(),run.SEAL)
        for j in run.task.VISITS:
            t,v=(run.task.row(j,d) for d in run.task.SAMPLES)
            self.assertEqual(t,dict(v,draw=0))
            self.assertNotEqual(run.stream(1,j,0),run.stream(1,j,1))

    def test_preview(self):
        # Compare the running single-row port to the existing twelve-row decoder.
        from refrain_run import decode_batch
        mask=torch.zeros(4096,dtype=torch.bool)
        mask[3]=mask[8:12]=True
        def score(v):
            z=torch.zeros(len(v),4096)
            z[:,1]=5.
            z.scatter_(1,torch.where(v==4,3,8+v%4),3.)
            return z
        def net(x,s):
            v=s[0][0]+1
            return score(v)[:,None],((v,),)
        run=SimpleNamespace(reader=SimpleNamespace(net=net,decode=lambda ids:str(ids)),
                            port=SimpleNamespace(mask=mask))
        z=torch.arange(12).view(-1,1)
        cases,_=decode_batch(run.reader,(score(z),((z,),)),mask,None,12,True)
        for j,row in enumerate(cases):
            tiny=z[j:j+1]
            text,n=body.preview(run,(score(tiny),((tiny,),),None))
            self.assertEqual(text,row["text"])
            self.assertEqual(n,len(row["ids"])+int(row["reason"]=="end"))
            self.assertEqual(tiny.item(),j)

    def test_sampler(self):
        # Earlier files print a different number. Establish the running value.
        self.assertIs(sample,original.sample)
        self.assertEqual((TEMPERATURE,run.TEMPERATURE),(.60,.60))
        mask=torch.zeros(4096,dtype=torch.bool)
        mask[10:16]=True
        x=torch.arange(4096)*.35
        distinct=0
        for i in range(36):
            g=torch.Generator().manual_seed(46+i)
            k,_=sample(x,g.get_state(),mask)
            u=torch.rand((),generator=g,dtype=torch.float64)
            def predict(t):
                q=(x.double().masked_fill(~mask,-torch.inf)/t).softmax(-1)
                return int((q.cumsum(-1)<=u).sum())
            self.assertEqual(k,predict(.60))
            distinct+=int(k!=predict(.80))
        self.assertGreater(distinct,0)

    def test_grading(self):
        example=dict(complete=1,down=0,wrong=0,opened=0,submitted=1,double=0,early=0)
        q=dict(job="diver",item="flute")
        self.assertEqual(run.task.score("write",q,"Lisa found a flute.",example,"Lisa","Beth"),(1,0))
        self.assertEqual(run.task.score("write",q,"Lisa",example,"Lisa","Beth"),(0,0))
        self.assertEqual(run.task.score("write",q,"Beth lost a flute.",example,"Lisa","Beth"),(0,1))


if __name__=="__main__":
    unittest.main()
