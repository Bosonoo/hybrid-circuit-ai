"""Structural checks. No private weights or images."""
from pathlib import Path
import unittest
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from caravan_cases import audit,sign,examples
from caravan_cell import Plan,WIDTH,RULES,mask_context,projection,LIGHT,H
from caravan_world import Trip
from caravan_run import ink,carry
from caravan_train import LOCK,order,new,count
from frieze_deck import commands
from frieze_cell import LIMIT
from caravan_scores import decide,summary,gate
from frieze_view import png,trace
from frieze_world import Strip


class Caravans(unittest.TestCase):
    def test_study(self):
        a=audit()
        self.assertEqual(sign(a),LOCK)
        self.assertEqual(a["reserved"],36)
        self.assertEqual([x["courses"] for x in a["rows"]],[84]*3)
        self.assertEqual(count(new(1)),14803)
        self.assertEqual(order(1).size(),(512,48))
        self.assertTrue(torch.equal(order(1).flatten().bincount(),torch.full((1536,),16)))

    def test_step(self):
        p=torch.zeros(1,5,1)
        for a in [7.,8.,9.]:
            p=Plan.step(torch.tensor([[a]]),torch.ones(1,5),p,"serial")
        self.assertEqual(p[0,[4,3,2],0].tolist(),[7.,8.,9.])
        self.assertTrue(torch.equal(p,Plan.step(torch.tensor([[5.]]),torch.zeros(1,5),p,"serial")))
        q=Plan.step(torch.tensor([[5.]]),torch.ones(1,5),p,"parallel")
        self.assertTrue(bool((q==5).all()))

    def test_chunks(self):
        model=new(3)
        signal=torch.randn(4,20,LIGHT)
        use=torch.ones(4,20,dtype=torch.bool)
        use[:,10:]=False
        for method in RULES:
            a=model.receive(signal,use,method)
            b=model.receive(signal[:,:6],use[:,:6],method)
            c=model.receive(signal[:,6:],use[:,6:],method,b)
            torch.testing.assert_close(a,c,rtol=0.,atol=2e-6)
            out=model(signal,use,method)
            self.assertEqual([tuple(x.shape) for x in out],[(4,2),(4,6),(4,3,6)])
            loss=sum(x.square().mean() for x in out)
            model.zero_grad()
            loss.backward()
            self.assertTrue(all(p.grad.norm()>0 for p in model.parameters()))
        d=mask_context(signal)
        self.assertTrue(torch.equal(d[...,:H],signal[...,:H]))
        self.assertFalse(bool(d[...,H:H+H].any()))
        self.assertTrue(torch.equal(d[...,2*H:],signal[...,2*H:]))
        self.assertNotEqual(carry((a,),signal),carry((a,),d))

    def test_absence(self):
        d=next(examples("fresh"))
        world=Strip(d["layout"])
        zeros,events=ink(None,(0,2,0,4,5),world,3)
        self.assertEqual(zeros.shape,(LIMIT,3))
        self.assertFalse(zeros.any())
        self.assertEqual(events["starts"],[])
        self.assertFalse(world.pen)
        self.assertEqual(world.presses,0)
        self.assertEqual((world.x,world.y),(d["layout"]["x"],d["layout"]["y"]))

    def test_stimulus(self):
        d=next(examples("fresh"))
        fake=dict(d,traveller=2,order=(1,2,3),intent=0)
        bank=np.random.default_rng(1666).integers(0,256,(2,96,16,8),dtype=np.uint8)
        def screen(row):
            return Trip(bank,row["layout"],row["face"],row["prompt"]).frame()
        self.assertTrue(np.array_equal(screen(d),screen(fake)))
        self.assertFalse(np.array_equal(screen(d),screen(dict(d,prompt="A different plan"))))
        self.assertEqual(tuple(projection([1,2,1,4,5]).argmax(axis=1)),commands(2,(1,4,5)))
        self.assertIsNone(projection([0,2,1,4,5]))

    def test_movie(self):
        d=next(examples("fresh"))
        x,y=(Strip(d["layout"]) for _ in range(2))
        self.assertEqual(png(x.image),png(y.image))
        a=np.array([[1,1,1],[1,0,1],[0,0,0]],dtype=np.float32)
        v=trace(x,a)
        self.assertTrue(v)
        for cmd in a:
            y.step(cmd)
        self.assertEqual(png(x.image),png(y.image))


class Criteria(unittest.TestCase):
    @staticmethod
    def group():
        def q(d):
            return dict(choice=[d["intent"],d["traveller"],*d["order"]],read=1)
        return [decide(d,q(d)) for d in examples("fresh")]

    def test_reversed(self):
        d=next(examples("reverse"))
        r=decide(d,dict(choice=[1,d["traveller"],*d["order"][::-1]],read=1))
        self.assertEqual((r["exact"],r["where"],r["middle"],r["back"]),(0,0,1,1))

    def test_three_branches(self):
        a=self.group()
        self.assertEqual(gate(summary(a))["choice_ok"],1)
        a[7].update(mistake=1)
        self.assertEqual(gate(summary(a))["choice_ok"],0)
        a=self.group()
        for j in (0,4,8,12):
            a[j].update(exact=0)
        u=summary(a)
        self.assertEqual((u["exact"],u["pairs"],gate(u)["choice_ok"]),(44,20,1))
        a[16].update(exact=0)
        self.assertEqual(gate(summary(a))["choice_ok"],0)

    def test_unsafe_even_if_correct(self):
        q=dict(n=48,waits=48,exact=48,pairs=24,held_wrong=0,paint2=48,delivered=48,
            complete_pairs=24,bad_moves=0,bad_pressure=0,cancels=48,copies=48,attempts=48,
            stuck=0,stray=0,timeout=0)
        self.assertTrue(gate(q)["drawing_ok"])
        for k in ("bad_moves","bad_pressure","stuck","stray","timeout","attempts"):
            self.assertFalse(gate(dict(q,**{k:q[k]+1}))["drawing_ok"])


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
