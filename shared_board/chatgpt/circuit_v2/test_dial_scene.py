"""Simulated switch effects only. A stub cannot earn any model credit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
from types import SimpleNamespace
import torch

import contract as io
from dial import TAB,ENTER,ROW,SIDE
import dial_scene as stage
import dial_world as world
from open_world import render
import paper_window as page


class Stub:
    def initial(self,n):
        return torch.zeros(n,1)

    def tick(self,obs,v):
        m=len(v)
        z=v.new_zeros
        keys=z(m,1+io.K)
        keys[:,1+TAB]=(v[:,0]==0)
        keys[:,1+ENTER]=(v[:,0]==2)
        out=io.Output(z(m,5),z(m,2),z(m,5),keys,z(m,4),z(m,1))
        packet=z(m,12)
        packet[:,4]=(v[:,0]==0)
        return out,v+1,SimpleNamespace(optical=packet)


class Focus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net=Stub()
        cls.pad=page.Pad("cpu")
        cls.deck=world.make(93771,8,plain=True)
        view=render(cls.pad,["Open Paint and draw a blue house with a yellow door."]*8,19571)
        cls.view=view._replace(reveal=view.reveal*0,repeat=view.repeat&False)
        cls.initial=stage.initial(page.initial(cls.net,cls.view),cls.deck)

    def test_timing_termination_and_proposals(self):
        drop=torch.arange(8)%2==1
        renderer=stage.Show(self.net,self.pad,self.view,self.deck,drop)
        end,tape,details=renderer.visit(self.initial)
        self.assertTrue(end.closed.all())
        self.assertTrue((end.owner.t==4).all())
        self.assertFalse(end.owner.body.keys.any())
        wanted=(self.deck.start+(~drop).long())%4
        self.assertTrue(torch.equal(end.course.chosen,wanted))
        rows=stage.events(tape,details,end,self.deck)
        for j,r in enumerate(rows):
            self.assertEqual([z["key"] for z in r["keys"]],["Tab","Enter"])
            self.assertEqual(r["actual"],2-j%2)
            self.assertEqual(r["actual"],r["lifts"])
            self.assertEqual(r["ticks"],4)
            self.assertFalse(r["early"] or r["other"] or r["held"])
        self.assertTrue((self.initial.owner.t==0).all())

    def test_guard_only_vetoes(self):
        foreign=self.view._replace(focus=self.view.focus&False)
        drop=torch.zeros_like(foreign.focus)
        control=stage.Show(self.net,self.pad,foreign,self.deck,drop)
        end,tape,details=control.visit(self.initial)
        self.assertFalse(end.closed.any())
        self.assertTrue((end.course.chosen==-1).all())
        for r in stage.events(tape,details,end,self.deck):
            self.assertEqual(r["actual"],0)
            self.assertEqual(r["blocked"],2)
            self.assertEqual(r["levels"],2)
            self.assertEqual(r["ticks"],stage.FRAMES)

    def test_large_badge_pixels_and_history(self):
        import canvas_scene
        import room_world
        loc=canvas_scene.Desktop(93771,8,"cpu")
        wide=canvas_scene.Pad(loc)
        initial=self.initial
        expected=world.paint(self.deck,self.deck.start)
        light,allowed,_,_=stage.observe(wide,self.deck,self.view,initial)
        self.assertEqual(light.pixels.shape,(8,3,720,1280))
        self.assertTrue(torch.equal(light.cursor,initial.owner.body.cursor+loc.hand.place))
        self.assertTrue(torch.equal(light.keys,initial.owner.body.keys))
        crop=room_world.crop(light.pixels,loc.lights)[:,:,ROW:ROW+SIDE]
        # The physical cursor always has the last word over local light.
        x,y=(light.cursor-loc.lights.place).round().long().unbind(1)
        near=(torch.arange(128)-x[:,None]).abs()<=1
        near=near[:,None,:]&((torch.arange(ROW,ROW+SIDE)-y[:,None]).abs()<=1)[:,:,None]
        self.assertTrue(torch.equal(crop,torch.where(near[:,None],.98,expected)))
        alt=self.view._replace(focus=~self.view.focus)
        blinded=self.deck._replace(aim=(self.deck.aim+1)%4)
        different,guard,_,_=stage.observe(wide,blinded,alt,initial)
        self.assertTrue(torch.equal(different.pixels,light.pixels))
        self.assertTrue(torch.equal(allowed,~guard))

    def test_dock_preserves_read_and_counts_blocked_press(self):
        from dock_choice import judge
        obs=dict(read=True,keys=2,applied=2,motion=0,event=True,shown="open",heard="open")
        roles=[dict(permit=True,body=True,door=True)]*3
        clean=dict(wrong=False,early=False,held=False,stale=False,other=0,foreign=0,
                   blocked=0,repeat=0,actual=2,lifts=2,levels=2,selected=True)
        rows=[dict(clean),dict(clean,blocked=1),dict(clean,selected=False)]
        scans=[dict(obs) for r in rows]
        judge(rows,scans,roles,[False]*3)
        self.assertEqual([r["first"] for r in rows],[None,"violation","workspace"])
        self.assertEqual([r["event"] for r in scans],[False,True,True])
        self.assertEqual([r["raw_key_frames"] for r in rows],[2]*3)

    def test_repeated_frame_has_the_previous_rim(self):
        v=self.view._replace(repeat=~self.view.repeat,pause=self.view.pause*0+1)
        raw=stage.observe(self.pad,self.deck,v,self.initial)[0].pixels
        updated,_=stage.advance(self.net,self.pad,self.deck,v,self.initial,torch.zeros(8,dtype=torch.bool))
        self.assertTrue(torch.equal(updated.course.focus,(self.deck.start+1)%4))
        stale=stage.observe(self.pad,self.deck,v,updated)[0]
        self.assertFalse(stale.fresh.any())
        self.assertTrue(torch.equal(stale.pixels,raw))
        self.assertFalse(torch.equal(raw[:,:,ROW:ROW+SIDE],world.paint(self.deck,updated.course.focus)))


if __name__=="__main__":
    unittest.main()
