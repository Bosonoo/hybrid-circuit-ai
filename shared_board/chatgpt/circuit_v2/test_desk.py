"""Physical simulation tests. Scripted events only in these unit fixtures."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import contract as io
import desk_ui as app
import mini_windows as w


class Desktop(unittest.TestCase):
    def setUp(self):
        self.n=10
        origin=w.CHECK
        self.board=w.screens(origin,w.colour.deck(origin,self.n)[3],"check")
        self.start=app.start(SimpleNamespace(live=None,body=io.rest(torch.full((self.n,2),80.))))
        self.assertEqual(self.board.frames.dtype,torch.uint8)

    def move(self,st,down,where=None):
        if where is not None:
            st=st._replace(body=io.rest(where.float()))
        b=st.body
        held=b.buttons*0.
        held[:,0]=float(down)
        q=held[:,0]*0.
        cmd=io.Command(q.bool(),b.cursor*0.,held,b.keys*0.,q)
        return app.apply(self.board,st,None,cmd)[0]

    def click(self,state,window,idx):
        loc=self.board.locations[torch.arange(self.n),window,idx]
        a=self.move(state,True,loc)
        self.assertTrue((a.window==window).all())
        a=self.move(a,False)
        self.assertTrue((app.view(a)==w.LOADING).all())
        for _ in range(11):
            a=self.move(a,False)
        return a

    def test_no_shortcut(self):
        s=self.start
        for _ in range(33):
            s=self.move(s,False)
        self.assertTrue((s.window==w.LAUNCH).all())
        bad=(self.board.identity[:,0]!=0).long().argmax(1)
        wrong=self.click(s,w.LAUNCH,bad)
        self.assertTrue((wrong.window==w.INERT).all())
        loc=self.board.locations[:,0,0]
        s=self.move(s,True,loc)
        s=s._replace(body=s.body._replace(cursor=self.board.locations[:,0,1].float()))
        s=self.move(s,False)
        self.assertTrue((s.window==w.LAUNCH).all())

    def test_physical_sample_and_sheet(self):
        s=self.start
        for j in (w.LAUNCH,w.TOOLS):
            sel=(self.board.identity[:,j]==0).long().argmax(1)
            s=self.click(s,j,sel)
            self.assertTrue((s.window==j+1).all())
        s=self.click(s,w.WELLS,1)
        self.assertTrue((s.window==w.SHEET).all())
        self.assertTrue(torch.equal((s.colour*255.).round().byte(),self.board.paint[:,1]))
        self.assertFalse(s.canvas.any())
        s=self.move(s,True)
        self.assertTrue((s.canvas.flatten(1).sum(1)==1).all())
        s=self.move(s,False)
        shot=app.observe(self.board,s)
        self.assertTrue(torch.equal(shot.pixels[:,:,9,115],s.colour))
        self.assertFalse(s.body.buttons.any())
        self.assertEqual(shot._fields,io.Observation._fields)

    def test_partitions(self):
        prior=set(s for s,_ in w.language(1))
        self.assertEqual(len(prior),256)
        for o in w.HELD+w.STRESS+(w.CHECK,):
            n=10 if o==w.CHECK else 40
            titles,labels=w.text(o,n)
            self.assertTrue(prior.isdisjoint(titles))
            self.assertLess(max(map(len,titles)),48)
            self.assertEqual(titles[:n],titles[n:2*n])
            self.assertEqual(titles[:n],titles[-n:])
            self.assertTrue(set(w.shapes.pairs("held")).issuperset(labels))


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
