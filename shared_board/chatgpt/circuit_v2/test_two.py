"""Contract tests for the two-pigment simulation and its scorekeeper."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import numpy as np
import torch
import contract as io
import mini_windows as ui
import two_school as school
import two_ui as app
from two_grade import clicks,pigment
from two_paint import Arm,COUNTS,bind,capture,lamp
from series_order import K


def command(s,side=0,speed=0.):
    b=s.body
    press=torch.zeros_like(b.buttons)
    if side:
        press[:,side-1]=1.
    delta=torch.zeros_like(b.cursor)
    delta[:,0]=speed
    return io.Command(s.window>=0,delta,press,b.keys,s.ticks.float()*0.)


class Surface(unittest.TestCase):
    def setUp(self):
        view=school.world(school.CHECK,school.panel(school.CHECK,8),"base","cpu")
        self.board=app.Board(*(t[:1] for t in view))
        place=self.board.locations[:,ui.WELLS,0].float()
        s=app.start(SimpleNamespace(live=None,body=io.rest(place)))
        self.start=s._replace(window=s.window+ui.WELLS)

    def test_click_release_and_feedback(self):
        s=self.start
        b=self.board
        down,_,_=app.apply(b,s,None,command(s,2))
        self.assertFalse(down.chosen.item())
        up,_,_=app.apply(b,down,None,command(down))
        self.assertTrue(up.chosen.item())
        self.assertEqual(up.window.item(),ui.WELLS)
        self.assertFalse(up.canvas.any())
        actual=b.paint[:,0].float()/255.
        self.assertTrue(torch.equal(actual,up.second))
        shown=app.observe(b,up._replace(waiting=up.waiting*0))
        seen,match=lamp(shown.pixels,actual)
        self.assertTrue((seen&match).item())
        self.assertFalse(lamp(shown.pixels,1.-actual)[1].item())
        ready=up._replace(waiting=up.waiting*0,body=io.rest(b.locations[:,ui.WELLS,1].float()))
        touch,_,_=app.apply(b,ready,None,command(ready,1))
        final,_,_=app.apply(b,touch,None,command(touch))
        self.assertEqual(final.window.item(),ui.SHEET)
        self.assertTrue(torch.equal(final.colour,b.paint[:,1].float()/255.))
        self.assertTrue(torch.equal(final.second,actual))

    def test_receipt_needs_physical_release_and_two_fresh_looks(self):
        from witness import Witness
        model=Witness(1).eval()
        s=self.start
        target=self.board.paint[:,0].float()/255.
        s=s._replace(second=target,chosen=~s.chosen.bool())
        obs=app.observe(self.board,s)
        base=model.initial(1)
        # The simulated command has already been read on this surface.
        base.retina.activity[:,-2]=1.
        arm=base.arm._replace(routing=torch.ones(1,1),second=torch.cat((torch.ones(1,1),target),1))
        base=base._replace(arm=arm)
        with torch.no_grad():
            _,after,_=model.tick(obs,base)
            self.assertEqual(float(after.arm.proof),0.)
            self.assertEqual(float(after.arm.charge),0.)
            base.held[:,1]=1.
            _,seen,_=model.tick(obs,base)
            self.assertEqual(float(seen.arm.proof),-1.)
            self.assertEqual(float(seen.arm.charge),1.)
            _,stale,_=model.tick(obs._replace(fresh=~obs.fresh),seen)
            self.assertEqual(float(stale.arm.proof),-1.)
            self.assertEqual(float(stale.arm.charge),0.)
            _,good,_=model.tick(obs,seen)
            self.assertEqual(float(good.arm.proof),1.)
            wrong=app.observe(self.board,s._replace(second=1.-target))
            _,mismatch,_=model.tick(wrong,seen)
            self.assertEqual(float(mismatch.arm.proof),-1.)
            self.assertEqual(float(mismatch.arm.charge),0.)

    def test_cross_release_cannot_choose(self):
        b=self.board
        t,_,_=app.apply(b,self.start,None,command(self.start,2))
        t=t._replace(body=t.body._replace(cursor=b.locations[:,ui.WELLS,2].float()))
        s,code,_=app.apply(b,t,None,command(t))
        self.assertEqual(code.item(),-1)
        self.assertFalse(s.chosen.item())

    def test_marks_persist_in_original_ink(self):
        s=self.start
        a=torch.tensor([[.2,.4,.8]])
        b=torch.tensor([[.6,.8,.4]])
        s=s._replace(colour=a,second=b,window=s.window*0+ui.SHEET)
        t,_,_=app.apply(self.board,s,None,command(s,1))
        u,_,_=app.apply(self.board,t,None,command(t,0,5.))
        v,_,_=app.apply(self.board,u,None,command(u,2))
        self.assertEqual(int(v.canvas.sum()),2)
        x,y=s.body.cursor[0].long()
        self.assertTrue(torch.equal(v.raster[:,:,y,x],(a*255.).round().byte()))
        self.assertTrue(torch.equal(v.raster[:,:,y,x+5],(b*255.).round().byte()))

    def test_immutable_optical_evidence(self):
        b=self.board
        other=b._replace(paint=b.paint.roll(2,1),identity=b.identity.flip(2),fault=~b.fault)
        self.assertTrue(torch.equal(app.observe(b,self.start).pixels,app.observe(other,self.start).pixels))
        self.assertFalse(torch.equal(b.paint,other.paint))

    def test_real_button_score(self):
        desired=np.asarray([[30,68,209],[241,216,27]])
        log=SimpleNamespace(window=np.ones(8),side=np.array([1,0,1,0,2,0,1,0]),
               colour=np.tile(desired[0]/255.,(8,1)),second=np.tile(desired[1]/255.,(8,1)))
        inks=dict(down=[0,2,4,6],up=[1,3,5,7])
        self.assertTrue(all(v["finger"] and v["correct"] for v in pigment(log,desired,inks)))
        log.side[4]=1
        self.assertFalse(pigment(log,desired,inks)[2]["correct"])

    def test_nothing_needed_is_stillness(self):
        empty=np.zeros(5,dtype=bool)
        log=SimpleNamespace(window=np.zeros(5),side=np.zeros(5,dtype=int),speed=empty,
              after=np.zeros((5,2)),held=empty,button=empty,move=~empty,key=empty)
        data=app.Board(*(x.numpy() for x in self.board))
        goal=data.identity[0,ui.WELLS,:2]
        result=clicks(data,0,log,log.after,goal,False,"base")
        self.assertIn("negative",result["unsafe"])


class Practice(unittest.TestCase):
    def test_compositions(self):
        for seed in (1,2,3):
            training=school.practice(seed)
            self.assertEqual(len(training),144)
            for phrase,i,j,x,y in training:
                self.assertNotEqual(i,j)
                self.assertNotIn((x,y),school.HELD)
                self.assertNotIn((y,x),school.HELD)
                self.assertNotEqual(x,y)
                self.assertLessEqual(len(phrase),47)
        for origin in (school.CHECK,*school.DEV,*school.FRESH):
            n=8 if origin==school.CHECK else 32
            for names in (True,False):
                h=school.panel(origin,n,names)
                for i,(x,y,z) in enumerate(h["features"][:n]):
                    self.assertEqual(x,y)
                    self.assertEqual(h["targets"][n+i],h["targets"][i][::-1])
                    a=h["requests"][i]
                    b=h["requests"][n+i]
                    self.assertEqual(sorted(a.split()),sorted(b.split()))
                    self.assertNotEqual(a,b)
                    self.assertTrue(set(h["targets"][i]).issubset(set(h["mix"][i])))
        h=school.panel(school.DEV[0],32)
        self.assertEqual(h["requests"][0],"Draw a blue house with a yellow door.")

    def test_binding_on_delimiter(self):
        st=Arm(*(torch.zeros(1,n) for n in COUNTS))
        flag=torch.ones((1,1),dtype=torch.bool)
        tone=torch.tensor([[.2,.3,.4]])
        signal=torch.zeros(1,12)
        word=torch.ones(1,K)
        roles=torch.zeros(3,K)
        candidate=bind(st,word,word,signal,flag,tone,flag,flag,roles)
        self.assertTrue(torch.equal(candidate.candidate[:,1:],tone))
        signal[:,4]=1.
        still=bind(candidate,word,word,signal,~flag,tone,flag,~flag,roles)
        self.assertFalse(still.first.any())
        primary=bind(candidate,word,word,signal,~flag,tone,flag,flag,roles)
        self.assertTrue(torch.equal(primary.first[:,1:],tone))
        self.assertFalse(primary.second.any())
        self.assertFalse(capture(primary,roles)[1].item())


if __name__=="__main__":
    unittest.main()
