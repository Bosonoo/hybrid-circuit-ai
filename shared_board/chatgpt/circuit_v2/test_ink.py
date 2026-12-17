"""Practice-only motor, blindness, pressure and rendering invariants."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
import ink_board as paper
from ink_test import materials,PRACTICE,RULES
import paper_window as w
import surface as ui
from weave import M,replay
from word_contact import BASE,D


class Pen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net,_=assembly.load("v2turn1/u000250.pt","cpu")
        cls.pad=w.Pad("cpu")
        _,_,cls.task,cls.board,_,_,_=materials(cls.pad,PRACTICE,2,RULES[0])

    @torch.no_grad()
    def test_independent(self):
        s=paper.blank(ui.start(self.net,self.task))
        # Only the start cursor may enter. A different hidden answer, role
        # or grade has no effect on either the observed board or body.
        twin=self.task._replace(screen=self.task.screen._replace(target=self.task.screen.target.flip(1)),
                                role=3-self.task.role)
        a=paper.blank(ui.start(self.net,twin))
        self.assertEqual(ck.differences(a,s),0.)
        x,_=paper.tick(self.net,self.board,s)
        y,_=paper.tick(self.net,self.board,a)
        self.assertEqual(ck.differences(x,y),0.)
        self.assertNotIn("target",self.board._fields)
        self.assertNotIn("role",self.board._fields)
        self.assertNotIn("answer",io.Observation._fields)

    def test_ink(self):
        state=paper.blank(ui.start(self.net,self.task))
        p=torch.tensor([[20.,111.]]*8)
        q=p+torch.tensor([6.,0.])
        active=torch.arange(8)%2==0
        canvas=paper.draw(state.canvas,p,q,active)
        self.assertTrue(canvas[active,111,20:27].all())
        self.assertTrue(torch.equal(canvas.flatten(1).sum(1),7*active))
        self.assertTrue(torch.equal(paper.draw(canvas,p,q,active&False),canvas))
        state=state._replace(body=io.rest(torch.tensor([[60.,60.]]*8)))
        before,_=paper.observe(self.board,state)
        after,_=paper.observe(self.board,state._replace(canvas=canvas))
        self.assertTrue(torch.any(before.pixels[active]!=after.pixels[active]))
        self.assertTrue(torch.equal(before.pixels[~active],after.pixels[~active]))

    @torch.no_grad()
    def test_interruption(self):
        s=paper.blank(ui.start(self.net,self.task))
        held=s.body.buttons.clone()
        held[:,0]=1.
        state=s._replace(held=self.board.interrupt,body=s.body._replace(buttons=held))
        out,row=paper.tick(self.net,self.board,state)
        self.assertTrue(out.stopped.all())
        self.assertFalse(row.applied.any())
        self.assertFalse(out.body.buttons.any())
        self.assertTrue(torch.equal(s.canvas,out.canvas))

    @torch.no_grad()
    def test_spelling(self):
        x=replay(self.net,self.pad,["Mip.","Click mip.","Mpi."," Click mip!","MIP!"])
        self.assertTrue(torch.equal(x[0,:M],x[1,:M]))
        self.assertTrue(torch.equal(x[4,:M],x[0,:M]))
        self.assertFalse(torch.equal(x[0,:M],x[2,:M]))
        self.assertTrue(torch.equal(x[1,M:],x[3,M:]))
        self.assertFalse(torch.equal(x[0,M:],x[1,M:]))

    @torch.no_grad()
    def test_held_not_label(self):
        cards,_,task,board,_,_,_=materials(self.pad,PRACTICE,2,RULES[0])
        state=paper.blank(ui.start(self.net,task))
        obs,_=paper.observe(board,state)
        x=replay(self.net,self.pad,["Drag mip."]*8)
        activ=state.live.retina.activity.clone()
        activ[:,BASE:BASE+D]=x
        activ[:,-2]=1.
        slow=state.live.slow.clone()
        slow.flatten(1)[:,:M]=x[:,:M]
        live=state.live._replace(retina=state.live.retina._replace(activity=activ),slow=slow)
        self.assertFalse(self.net.redirect(obs,live).any())
        buttons=obs.buttons.clone()
        buttons[:,0]=1.
        self.assertTrue((self.net.redirect(obs._replace(buttons=buttons),live)>.99).all())


if __name__=="__main__":
    unittest.main()
