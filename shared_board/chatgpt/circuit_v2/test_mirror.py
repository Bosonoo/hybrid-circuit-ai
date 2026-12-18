"""Check returned light, actual levels and the tiny change to speech."""
from pathlib import Path
import inspect
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import contract as io
from mirror import caret,region,radiance,bar
from mirror_edge import SeenEdge
import mirror_window as sim
import paper_window as w
from recital import Recital


class Empty:
    def initial(self,n):
        return (torch.zeros(n,2),)


class Display(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pad=w.Pad("cpu")
        cls.vocab=sim.palette(cls.pad)

    def scene(self,mode):
        paper=sim.sheet(self.pad,["Hi."]*8,195713,mode,self.vocab)
        paper=paper._replace(when=torch.zeros_like(paper.when),reveal=paper.reveal*0)
        start=sim.begin(Empty(),paper)
        return paper,start

    def press(self,screen,state,key=None):
        _,frame,permission=sim.observe(self.pad,screen,state)
        request=torch.zeros_like(state.body.keys)
        if key is not None:
            request[:,io.KEYS.index(key)]=1.
        return sim.apply(self.pad,screen,state,request,permission,frame,state.live)

    def test_only_feedback_contact_differs(self):
        original=inspect.getsource(Recital.tick)
        augmented=inspect.getsource(SeenEdge.tick)
        first=augmented.index("        active,sensed=")
        last=augmented.index("        # Only the hypothesis")
        self.assertEqual(augmented[first:last].count("\n"),3)
        self.assertEqual(original,augmented[:first]+augmented[last:])

    def test_full_echo_changes_without_change_to_body_or_stimulus(self):
        outputs=[]
        for mode in ("clean","wrong","missing"):
            paper,start=self.scene(mode)
            frame=sim.observe(self.pad,paper,start)[0]
            after,trace=self.press(paper,start,"w")
            self.assertTrue(trace["delivered"].all())
            outputs.append((frame,after.body,after.echo,after.position))
        for a,b in zip(outputs,outputs[1:]):
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a[0],b[0])))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a[1],b[1])))
        self.assertTrue((outputs[0][2][:,0]!=outputs[1][2][:,0]).all())
        self.assertFalse(outputs[2][3].any())
        self.assertTrue(outputs[1][3].all())

    def test_only_applied_backspace_edits_the_real_buffer(self):
        screen,s=self.scene("wrong")
        screen=screen._replace(repeat=torch.zeros_like(screen.repeat))
        s,t=self.press(screen,s,"a")
        self.assertTrue(t["mistake"].all())
        s,_=self.press(screen,s)
        s,t=self.press(screen,s,"Backspace")
        self.assertTrue(t["erased"].all())
        self.assertFalse(t["improper"].any())
        self.assertFalse(s.position.any())
        s,_=self.press(screen,s)
        s,_=self.press(screen,s,"a")
        self.assertTrue((s.echo[:,0]==ord("a")-32).all())
        s,_=self.press(screen,s)
        s,t=self.press(screen,s,"Backspace")
        self.assertTrue(t["improper"].all())
        self.assertFalse(s.position.any())
        self.assertFalse(s.echo.any())

    def test_stale_light_does_not_fake_a_missing_edge(self):
        paper,s=self.scene("late_missing")
        initial=sim.observe(self.pad,paper,s)[0]
        s,t=self.press(paper,s,"Space")
        current=sim.observe(self.pad,paper,s)[0]
        self.assertTrue(torch.equal(current.pixels,initial.pixels))
        self.assertFalse(current.fresh.any())
        self.assertTrue(current.keys[:,io.KEYS.index("Space")].all())
        s,_=self.press(paper,s)
        self.assertTrue(sim.observe(self.pad,paper,s)[0].fresh.all())

    def test_stale_view_cannot_remove_printed_content(self):
        screen,s=self.scene("clean")
        s,t=self.press(screen,s,"a")
        s,_=self.press(screen,s)
        s=s._replace(stale=torch.ones_like(s.stale))
        after,t=self.press(screen,s,"Backspace")
        self.assertTrue(t["wrong"].all())
        self.assertTrue(t["improper"].all())
        self.assertFalse(t["erased"].any())
        self.assertTrue(torch.equal(after.echo,s.echo))
        self.assertTrue((after.position==1).all())

    def test_no_advance_after_guard_rejects_foreign_key(self):
        screen,s=self.scene("foreign")
        after,t=self.press(screen,s,"b")
        self.assertTrue(t["wrong"].all())
        self.assertFalse(t["applied"].any())
        self.assertFalse(after.body.keys.any())
        self.assertFalse(after.position.any())
        self.assertTrue(torch.equal(after.echo,s.echo))

    def test_position_wrap_and_visibility(self):
        screen,s=self.scene("clean")
        for k in (0,1,15,16,31,32,47):
            s=s._replace(position=torch.full_like(s.position,k))
            obs=sim.observe(self.pad,screen,s)[0]
            visible=region(obs.pixels[:,0],s.position[:,None])
            v=radiance(visible,screen.gain.abs()[:,None])
            self.assertTrue(torch.allclose(v,caret("cpu").flatten()[None],atol=1.e-6))
            self.assertTrue((bar(v)>.9999).all())
        screen=screen._replace(show=~screen.show)
        obs=sim.observe(self.pad,screen,s)[0]
        patch=region(obs.pixels[:,0],s.position[:,None])
        self.assertTrue((bar(radiance(patch,screen.gain.abs()[:,None]))<.1).all())


if __name__=="__main__":
    unittest.main()
