"""Deterministic tests of the synthetic page. No model file required."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from leaf_cases import cases,COPY,COLOUR,match
from leaf_trial import Paper
from typeset import Typeset,prototypes,identical,part,replace,shape_signs,piece_table,Sheet
from typeset_retry import Retry,Delayed


class PageProbe(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_display_control(self):
        world=Paper(8)
        samples=cases(8)
        obj=SimpleNamespace(type_shapes=prototypes(world.faces[:2]))
        owning=[COPY+" "+x[0] for x in samples]
        original,cells=world.render(owning,"clean")
        data,valid=Typeset.typeset_cells(obj,original)
        self.assertTrue(valid.all())
        self.assertTrue(torch.equal(data,cells))
        mark=shape_signs()[0].flatten()
        self.assertTrue(identical(original[:,:8,16:24].flatten(1),mark).all())
        missing,_=world.render(owning,"missing")
        self.assertFalse(identical(missing[:,:8,16:24].flatten(1),mark).any())
        original[0,16:112,:]=0.
        self.assertFalse(Typeset.typeset_cells(obj,original)[1][0])

    def test_visible_paper_stays_outside_the_owner_area(self):
        world=Paper(8)
        examples=cases(8)
        self.assertEqual(examples,cases(64)[:8])
        for j,(x,y) in enumerate(examples):
            world.note[j,:len(x)]=torch.tensor([ord(u)-32 for u in x])
            world.used[j]=len(x)
        obj=SimpleNamespace(type_shapes=prototypes(world.faces[:2]))
        for text in [COPY,COLOUR]:
            seen=[]
            for variant in ("self","twin","blank"):
                world.sheet=variant
                picture,cells=world.render([text]*8,"clean")
                read,valid=Typeset.typeset_cells(obj,picture)
                self.assertTrue(valid.all())
                self.assertTrue(torch.equal(cells,read))
                seen.append(read)
            self.assertTrue(torch.equal(seen[0][:,:41],seen[1][:,:41]))
            self.assertTrue(torch.equal(seen[0][:,:41],seen[2][:,:41]))
            self.assertTrue(torch.equal(seen[0][:,41:],seen[1][world.rows^1,41:]))
            self.assertTrue((seen[2][:,41]==95).all())
            self.assertTrue((seen[0][:,41:]!=seen[1][:,41:]).any(-1).all())
        self.assertFalse(match("white coat.","white coat.","colour"))
        self.assertTrue(match("WHITE.","white coat.","colour"))
        self.assertFalse(match("","", "copy"))

    def test_piece_boundaries_and_streams(self):
        codec=SimpleNamespace(get_vocab_size=lambda:5,decode=lambda i:["ab","A","\n","a\n","\u2603"][i[0]])
        v=piece_table(codec)
        self.assertTrue((v[:8]==-1).all())
        self.assertEqual(v[8].tolist(),[65,66])
        self.assertTrue((v[10:]==-1).all())
        state=((torch.randn(4,17),torch.randn(4,3)),(torch.ones(4,33),))
        i=torch.tensor([0,2])
        after=part(state,i.flip(0))
        new=replace(state,after,i)
        self.assertTrue(torch.equal(new[0][0],state[0][0][[2,1,0,3]]))
        self.assertTrue(torch.equal(new[1][0],state[1][0]))

    def test_only_one_retry_and_only_on_fresh_evidence(self):
        q=torch.zeros(4,dtype=torch.long)
        b=q.bool()
        obs=SimpleNamespace(pixels=torch.zeros(4,3,128,128))
        obs.pixels[3,0,8,0]=.8
        s=Sheet(None,None,q,q,~b,~b,~b,~b,b,q,b)
        d=Delayed(*s,q.float()+11,torch.tensor([0,1,0,0]).bool())
        def failed(*args):
            ready=torch.tensor([1,1,0,1]).bool()
            return None,s._replace(busy=~ready,accepted=~ready,fault=ready),dict(
                  begin=b,confirmed=b,ready=ready,receipt=~b)
        with patch.object(Typeset,"tick_sheet",failed):
            _,out,info=Retry.tick_sheet(Retry.__new__(Retry),obs,d)
        self.assertEqual(out.fault.tolist(),[False,True,False,True])
        self.assertEqual(info["retry"].tolist(),[True,False,False,False])
        self.assertEqual(out.busy.tolist(),[True,False,True,False])
        self.assertEqual(out.duration.tolist(),[0.,12.,11.,11.])
