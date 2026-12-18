"""Exercise both instruments, raw screen and the examiner in isolation."""
from pathlib import Path
from types import SimpleNamespace
import io
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import contract
import mini_windows as ui
import workshop_ui as app
import workshop_grade as grade
from width import evidence,signals


class Instruments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.orig=app.lesson.SPLITS["check"][0]
        cls.rows=app.requests(cls.orig)
        cls.n=len(cls.rows)
        cls.a=app.desktop(cls.rows,cls.orig,"cpu",False)
        cls.b=app.desktop(cls.rows,cls.orig,"cpu",True)

    def state(self,xy,window):
        me=SimpleNamespace(body=contract.rest(xy),live=None)
        s=app.start(me)
        return s._replace(window=s.window+window)

    def do(self,board,s,side):
        b=s.body
        levels=b.buttons.clone().zero_()
        if side:
            levels[:,side-1]=1
        cmd=contract.Command(s.side.bool()&False,torch.zeros_like(b.cursor),levels,b.keys,s.side*0)
        return app.apply(board,s,None,cmd)

    def test_causal_design_offsets(self):
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(self.a[:-1],self.b[:-1],strict=True)))
        self.assertTrue(torch.equal(self.a.roles,1-self.b.roles))
        for k in ("check","dev"):
            for o in app.lesson.SPLITS[k]:
                rows=app.requests(o)
                n=len(rows)//2
                self.assertEqual(n,sum(r["kind"] for r in rows))
                for r,s in zip(rows[:n],rows[n:],strict=True):
                    self.assertNotEqual(r["a"],s["a"])
                    self.assertEqual(r["request"],s["request"])
                    self.assertEqual(r["kind"],s["kind"])
                    self.assertLessEqual(len(s["request"]),47)
        c,k=grade.expected(self.a,self.rows)
        r,t=grade.expected(self.b,self.rows)
        self.assertTrue(torch.equal(c,1-r) and torch.equal(k,t))

    def test_only_physical_sample_changes(self):
        for flip in (True,False):
            _,_,image,truth=app.symbols(self.orig,flip)
            stamps,profiles=evidence(image)
            votes=torch.stack(((profiles[:,:,4]<.2).float(),(profiles[:,:,4]>.2).float()),-1)
            self.assertTrue(torch.allclose(truth,signals(stamps,votes).abs()))
        s=self.state(torch.full((self.n,2),57.),ui.TOOLS)
        x=app.observe(self.a,s)
        y=app.observe(self.b,s._replace(thick=~s.thick,selected=1-s.selected))
        self.assertTrue(all(torch.equal(u,v) for u,v in zip(x,y,strict=True)))

    def test_width_follows_exact_actual_choice_even_if_wrong(self):
        for board in (self.a,self.b):
            for index in (0,1):
                sel=(board.identity[:,ui.TOOLS]==index).long().argmax(1)
                pos=board.locations[torch.arange(self.n),ui.TOOLS,sel]
                s=self.state(pos,ui.TOOLS)
                down,_,_=self.do(board,s,1)
                self.assertTrue((down.selected==-1).all())
                after,code,_=self.do(board,down,0)
                self.assertTrue(((code==index)&(after.selected==index)&(after.window==ui.WELLS)).all())
                self.assertTrue(torch.equal(after.thick,board.roles[:,index].bool()))
                packed=io.BytesIO()
                torch.save((board,after),packed)
                packed.seek(0)
                with torch.serialization.safe_globals([app.Board,app.State,contract.Body]):
                    a,b=torch.load(packed,weights_only=True)
                self.assertTrue(torch.equal(b.selected,after.selected) and torch.equal(a.roles,board.roles))

    def test_actual_raster_not_hidden_centreline(self):
        s=self.state(torch.full((self.n,2),61.),ui.SHEET)
        s=s._replace(thick=torch.arange(self.n)%2==0,colour=s.colour*.5)
        a,_,draw=self.do(self.a,s,1)
        self.assertTrue(draw.all())
        self.assertTrue((a.canvas.sum((1,2))==1).all())
        self.assertTrue(torch.equal(a.visible.sum((1,2)),torch.where(s.thick,9,1)))
        a=a._replace(body=contract.rest(torch.full((self.n,2),75.)))
        p=app.observe(self.a,a)[0]
        before=app.observe(self.a,s._replace(body=a.body))[0]
        for i in range(self.n):
            mask=a.canvas[i].numpy()
            expected,rgb=grade.width_grade.footprint([mask],np.full((2,3),64),bool(s.thick[i]))
            self.assertTrue(np.array_equal(expected,a.visible[i].numpy()))
            self.assertTrue(np.array_equal(rgb,a.raster[i].numpy()))
            self.assertTrue(torch.allclose(p[i,:,a.visible[i]],a.raster[i,:,a.visible[i]].float()/255))
            self.assertTrue(torch.equal(p[i,:,~a.visible[i]],before[i,:,~a.visible[i]]))

    def test_grader_reindexes_events_only_on_toolbar(self):
        goals,_=grade.expected(self.a,self.rows)
        old=torch.tensor([[0,1,2,3,0,1,-1]]*self.n)
        w=torch.tensor([[ui.TOOLS]*4+[ui.WELLS,ui.SHEET,ui.TOOLS]]*self.n)
        from collections import namedtuple
        trace=namedtuple("Trace","window effect")(w,old)
        board,events=grade.exam(self.a,trace,goals)
        self.assertTrue(torch.equal(events.effect[:,2:],old[:,2:]))
        self.assertTrue((events.effect[torch.arange(self.n),goals]==0).all())
        self.assertTrue((events.effect[torch.arange(self.n),1-goals]==1).all())
        self.assertTrue(torch.equal(board.identity[:,ui.WELLS],self.a.identity[:,ui.WELLS]))
        self.assertTrue(torch.equal(old[:,0],torch.zeros_like(goals)))


if __name__=="__main__":
    unittest.main()
