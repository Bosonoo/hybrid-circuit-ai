"""Geometry and counterfactual tests. No trained model or held-out panels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch

import dial
import dial_world as old
import glance as g
import glance_probe as t
import glance_world as w
from glance_scores import replay


class Binding(unittest.TestCase):
    def test_peaks(self):
        a=torch.zeros(2,48,128)
        b=a.clone()
        a[0,4,8:12]=1
        a[0,26,49]=.6
        a[1,4,8]=1
        a[1,4,29]=.9
        b[0,6,12]=1
        b[1,30,31]=1
        f=g.spatial(a,b)
        self.assertTrue(torch.equal(f,torch.tensor([[1,1,.6,1,0,1],[1,1,.9,1,0,0]])))
        self.assertTrue(torch.equal(g.spatial(a.roll(64,-1),b)[:,5],torch.zeros(2)))

    def test_moved_patch(self):
        r=torch.Generator().manual_seed(6131)
        x=torch.full((2,3,48,128),.5)
        glyph=torch.rand((1,1,11,11),generator=r)
        x[0,:,10:21,20:31]=glyph
        x[1,:,15:26,54:65]=1.-glyph
        icon,_=g.maps(x,glyph)
        self.assertTrue(torch.equal(icon[0].roll((5,34),(0,1)),icon[1]))

    def test_negative_actions(self):
        batch=w.make("partial",8,origin=20601629)
        a=t.score(batch,torch.zeros(8,4,6),torch.zeros(3,6),False)
        self.assertEqual(a["summary"]["denied"],0)
        self.assertEqual(a["summary"]["yes"],0)

    def test_live_choice(self):
        import glance_test as run
        from test_dial_scene import Stub
        pad=run.paper.Pad("cpu")
        d=w.make("grey",8,20601629,force=0)
        view=run.lab.render(pad,["Open Paint and draw a blue house with a yellow door."]*8,20601629)
        view=view._replace(reveal=view.reveal*0,repeat=view.repeat&False)
        from collections import namedtuple
        Packet=namedtuple("Packet","optical")
        class Probe(Stub):
            def tick(self,obs,v):
                y,after,p=super().tick(obs,v)
                return y,after,Packet(p.optical)
        model=Probe()
        s=run.initial(run.paper.initial(model,view),d)
        self.assertEqual(run.hidden(model,pad,d,view,s),0)
        lost=torch.arange(8)%2==0
        loop=run.Show(model,pad,view,d,lost)
        out,tape,extra=loop.exposures(s,view,d,lost)
        self.assertTrue((out.owner.t==4).all())
        self.assertTrue(torch.equal(out.course.chosen,(d.start+(~lost).long())%4))
        self.assertFalse(s.owner.t.any())
        answer=run.old.events(tape,extra,out,d)
        self.assertEqual(sum(e["lifts"] for e in answer),12)
        stopped=view._replace(focus=~view.focus)
        out,tape,extra=loop.exposures(s,stopped,d,lost)
        self.assertFalse(out.closed.any())
        self.assertTrue((out.course.chosen<0).all())
        self.assertTrue(all(e["blocked"]==2 for e in run.old.events(tape,extra,out,d)))

    def test_original_patch(self):
        d=w.make("centred",16,origin=20601629)
        original=old.paint(d,d.start)
        start=dial.ROW-w.TOP
        actual=w.paint(d,d.start)[:,:,start:start+19]
        for j in range(4):
            x=slice(7+32*j,26+32*j)
            self.assertTrue(torch.equal(original[:,:,:,x],actual[:,:,:,x]))

    def test_extras(self):
        for kind in w.STYLES:
            deck=w.make(kind,8,origin=20601629)
            light=w.paint(deck,deck.start)
            if kind=="grey":
                self.assertTrue(torch.equal(light[:,0],light[:,1]))
                self.assertTrue(torch.equal(light[:,2],light[:,1]))
            self.assertEqual(tuple(light.shape),(8,3,48,128))
            another=deck._replace(aim=deck.aim.roll(1),start=deck.start.roll(1))
            self.assertTrue(torch.equal(light,w.paint(another,deck.start)))
            item={"start":deck.start.tolist(),"aim":deck.aim.tolist(),"mode":deck.mode.tolist()}
            fake=torch.ones(8,4,6)
            weights=torch.zeros(3,6)
            weights[1,0]=8.
            proposal=t.score(deck,fake,weights,True)
            self.assertEqual(replay(proposal,True,item,14)["lost"],8)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
