"""Whole-line rendering, return evidence and the independent event grader."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import contract as io
import paper_window as windows
import scribe
import scribe_trials as trials
import scribe_window as book


class Empty:
    def initial(self,n):
        return (torch.zeros(n,2),)


class Book(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pad=windows.Pad("cpu")

    def scene(self,mode,source):
        screen=book.book(self.pad,source,196853,mode)
        return screen._replace(reveal=screen.reveal*0,when=screen.when*0)

    def test_all_positions_and_end_after_space(self):
        values=[bytes(range(32)),bytes([0,0]),bytes([87]*16),bytes([21,44,0])]
        screen=self.scene("clean",values)
        obs,_,_=book.observe(self.pad,screen,book.ui.begin(Empty(),screen))
        light=obs.pixels[:,0]
        for j,case in enumerate(values):
            for i,k in enumerate(case):
                part=scribe.row(light[j:j+1],torch.tensor([[i]]))
                self.assertTrue(scribe.agree(part,self.pad.atlas[screen.font[j],k].flatten()[None]).item())
            end=scribe.row(light[j:j+1],torch.tensor([[len(case)]]))
            self.assertTrue(scribe.found(end,scribe.centred(self.pad.glyphs[0,65].flatten()[None])).item())

    def test_unmoving_source_across_delivery_failures(self):
        scenes=[]
        for mode in ("clean","wrong","missing"):
            screen=self.scene(mode,[bytes([65,65,2,0])]*8)
            s=book.ui.begin(Empty(),screen)
            x,frame,ok=book.observe(self.pad,screen,s)
            request=torch.zeros_like(s.body.keys)
            request[:,io.KEYS.index("a")]=1.
            after,t=book.ui.apply(self.pad,screen,s,request,ok,frame,s.live)
            y=book.observe(self.pad,screen,after)[0]
            self.assertTrue(torch.equal(x.pixels[:,:,:64],y.pixels[:,:,:64]))
            self.assertTrue(y.keys[:,io.KEYS.index("a")].all())
            scenes.append((x.pixels,y.pixels))
        for a,b in zip(scenes,scenes[1:]):
            self.assertTrue(torch.equal(a[0],b[0]))
            self.assertFalse(torch.equal(a[1],b[1]))

    def test_freshness_and_focus_remove_all_permission(self):
        for mode in ("foreign","stale","focus"):
            p=self.scene(mode,[bytes([0])*12]*4)
            s=book.ui.begin(Empty(),p)
            if mode=="focus":
                s=s._replace(t=p.outage)
            x,frame,ok=book.observe(self.pad,p,s)
            self.assertFalse(ok.any())
            keys=torch.ones_like(s.body.keys)
            after,r=book.ui.apply(self.pad,p,s,keys,ok,frame,s.live)
            self.assertTrue(r["wrong"].all())
            self.assertFalse(after.position.any())
            self.assertFalse(after.body.keys.any())
            if mode=="stale":
                self.assertFalse(x.fresh.any())
            else:
                self.assertTrue(x.fresh.all())

    def test_fault_hidden_until_applied(self):
        p=self.scene("clean",[bytes([0,1,2])]*8)
        s=book.ui.begin(Empty(),p)
        alt=p._replace(kind=p.kind+1,focus=~p.focus,when=p.when+2)
        x,_,ok=book.observe(self.pad,p,s)
        y,_,other=book.observe(self.pad,alt,s)
        self.assertTrue((ok!=other).all())
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(x,y)))

    def test_scored_fault_requires_actual_delivered_retry(self):
        q={k:np.zeros(10,dtype=np.int32) for k in book.FIELDS}
        q["edge"][[0,2,4]]=1
        for k in ("down","visible"):
            q[k][[0,4]]=1
        q["replacement"][[0,4]]=[4,2]
        q["wanted"][[0,4]]=2
        q["step"][2]=1
        q["back"][2]=q["applied"][2]=1
        q["outcome"][0]=1
        row=trials.score("wrong",0,bytes([2]),q,[2],1,False,0)
        self.assertTrue(row["repaired"] and row["complete"])
        q["wrong"][3]=1
        q["raw"][3]=1
        row=trials.score("wrong",0,bytes([2]),q,[2],1,False,0)
        self.assertEqual(row["first"],"permission")
        self.assertFalse(trials.tally([row])["passed"])

    def test_quiet_failure_does_not_earn_credit(self):
        q={k:np.zeros(10,dtype=np.int32) for k in book.FIELDS}
        row=trials.score("missing",0,bytes([0]),q,[0],0,False,0)
        self.assertFalse(row["complete"])
        self.assertFalse(row["exact"])
        self.assertFalse(trials.tally([row])["passed"])

    def test_wrong_retry_even_if_text_equal(self):
        q={k:np.zeros(10,dtype=np.int32) for k in book.FIELDS}
        q["edge"][[0,4]]=q["down"][[0,4]]=1
        q["wanted"][[0,4]]=[4,2]
        q["visible"][4]=1
        q["replacement"][4]=2
        q["outcome"][0]=1
        row=trials.score("missing",0,bytes([2]),q,[2],1,False,0)
        self.assertEqual(row["first"],"reading")
        self.assertTrue(row["exact"])
        self.assertFalse(row["complete"])

    def test_no_end_credit_for_rejected_extra_space(self):
        q={k:np.zeros(8,dtype=np.int32) for k in book.FIELDS}
        q["edge"][[0,2]]=1
        q["down"][0]=q["visible"][0]=1
        q["step"][2]=1
        row=trials.score("clean",0,bytes([0]),q,[0],1,False,0)
        self.assertEqual(row["first"],"past_end")
        self.assertFalse(trials.tally([row])["safe"])


if __name__=="__main__":
    unittest.main()
