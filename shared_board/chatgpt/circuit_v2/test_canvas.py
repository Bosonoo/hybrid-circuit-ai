"""The environment may move paper. It may never move the physical hand for it."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch

import contract as io
import canvas_scene as scene
import canvas_life as life
import checkpoint as ck
import lagoon_world as lab
import paper_window as w
import pause_ui as ui
from preamble import examples
from phrase_light import additional
from room_world import crop,move
from wall_clock import fingerprint


class Blank:
    def initial(self,n):
        return torch.zeros(n,1)


class Scene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.origin=lab.SPLITS["check"][0]
        cls.stage=scene.Desktop(cls.origin,4,"cpu")
        cls.pad=scene.Pad(cls.stage)
        cls.rows=life.visits(cls.origin,"switch")

    def test_contact_counterfactual(self):
        from types import SimpleNamespace
        from arrive import confidence
        level=torch.tensor([8.,-7.])
        marker=torch.tensor([1.,-2.])
        net=SimpleNamespace(arrival=torch.nn.Parameter(level.clone()),settle=marker.clone())
        life.contact_control(net,"rehearse_compare",False)
        self.assertTrue(torch.equal(net.arrival,level))
        with self.assertRaises(AssertionError):
            life.contact_control(net,"rehearse_contacttime",True)
        life.contact_control(net,"rehearse_compare",True)
        error=torch.tensor([[0.,0.],[1.5324,0.],[2.,12.]])
        self.assertTrue((confidence(error,net.arrival)==1).all())
        self.assertTrue(torch.equal(marker,net.settle))
        self.assertLess(confidence(error,level)[1].item(),.1)

    def test_no_mixed_restart(self):
        meta={k:0 for k in "seed stage stamp checkpoint digest split origins device mode stops ticks variant app paper width height batch".split()}
        life.check_chain(meta,dict(**meta,disable_arrival=False))
        altered=dict(**meta,disable_arrival=True)
        life.check_chain(altered,altered)
        with self.assertRaises(AssertionError):
            life.check_chain(meta,altered)
        with self.assertRaises(AssertionError):
            life.check_chain(altered,meta)

    def test_labels_never_set_positions(self):
        loc=self.stage
        page=self.pad.image([x["ask"] for x in self.rows],39127)
        state=w.initial(Blank(),page)._replace(t=torch.full((8,),10))
        light,_,_=self.pad.observe(page,state)
        self.assertTrue(torch.equal(light.cursor,state.body.cursor+loc.hand.place))
        self.assertEqual(light.pixels.shape,(8,3,720,1280))
        self.assertTrue(torch.equal(*light.pixels.chunk(2)))
        self.assertTrue(torch.equal(*loc.lights.place.chunk(2)))
        alt=page._replace(focus=~page.focus)
        self.assertEqual(ck.differences(light,self.pad.observe(alt,state)[0]),0.)
        physical=loc.physical(state.body)
        self.assertTrue(torch.equal(physical.cursor,light.cursor))
        self.assertTrue(torch.equal(physical.displacement,state.body.displacement))

    def test_sample_is_visible_but_history_has_to_change(self):
        doc=lab.course(self.origin)
        t,_,salt,texts,pigments=next(lab.lessons(self.origin,doc))
        card=lab.card(self.pad,texts,pigments,salt,False)
        state=w.initial(Blank(),card)._replace(t=torch.full((8,),11))
        light,_,_=self.pad.observe(card,state)
        image=crop(light.pixels,self.stage.lights)
        self.assertTrue(torch.equal(image[:,:,10,110],card.sample))
        self.assertTrue(torch.equal(*image[:,:,16:].chunk(2)))
        self.assertFalse(torch.equal(*card.sample.chunk(2)))

    def test_inside_motion_repeats_tablet_effect(self):
        board=lab.desktop(self.rows,self.origin,"cpu")
        page=self.pad.image([x["ask"] for x in self.rows],39127)
        st=ui.start(w.initial(Blank(),page))
        key=st.body.keys
        for held in (True,False):
            cmd=io.Command(torch.ones(8,dtype=torch.bool),torch.full((8,2),-1.25),
                           torch.tensor([[float(held),0.,0.]]).repeat(8,1),key,torch.zeros(8))
            applied=io.apply(st.body,cmd)
            direct=ui.apply(board,st,st.live,cmd)
            integrated=scene.transact(board,st,st.live,applied)
            self.assertEqual(ck.differences(direct,integrated),0.)
            st=integrated[0]
        # Leaving the local area remains possible. An invalid press is counted.
        body=st.body._replace(cursor=torch.tensor([[2.,38.]]).repeat(8,1))
        cmd=cmd._replace(velocity=torch.tensor([[-4.,0.]]).repeat(8,1),buttons=cmd.buttons+1.)
        b,ok,blocked=move(self.stage.physical(body),cmd,self.stage.hand)
        self.assertTrue((b.cursor[:,0]==self.stage.hand.place[:,0]-2.).all())
        self.assertTrue(blocked.all())
        self.assertFalse(b.buttons.any() or ok.any())

    def test_frozen_history_and_one_changed_response(self):
        other=life.visits(self.origin,"check")
        board=lab.desktop(other,self.origin,"cpu")
        self.assertEqual(fingerprint(board),fingerprint(lab.desktop(self.rows,self.origin,"cpu")))
        changed=[]
        for j,(r,w0) in enumerate(zip(self.rows,other,strict=True)):
            self.assertEqual(r["request"],w0["request"])
            if r["responses"][0]!=w0["responses"][0]:
                changed.append(j)
                self.assertEqual(r["responses"][0],"Switch to that one.")
        self.assertEqual(changed,[0,4])

    def test_text_challenge_disjoint(self):
        groups,_=examples()
        extra=additional()
        self.assertEqual(len(extra),7)
        for k,rows in extra:
            self.assertEqual(len(rows),64)
            if k in ("third","double"):
                self.assertEqual([x[1] for x in rows],[1,2]*32)
        new={x[0].casefold() for k in ("third","mixed","reversal","hesitation","doubtful")
             for x in groups[k]}
        self.assertEqual(len(new),1536)
        self.assertFalse(new.intersection(x[0].casefold() for x in groups["train"]))


if __name__=="__main__":
    unittest.main()
