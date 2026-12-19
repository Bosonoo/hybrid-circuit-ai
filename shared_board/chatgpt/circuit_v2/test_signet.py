"""Scope, pairing, inheritance and control failures before simulator testing."""
import unittest
import torch
import assembly
import defer_cell as d
import join_signet as js
import signet as s
import signet_exam as ex
import test_postmark as prior
import thread_memory as t
import thread_world as w


class Joined(unittest.TestCase):
    def test_cleared(self):
        initial=prior.synthetic(2)
        key=torch.rand(2,s.WIDTH+t.ROWS)+.01
        charges=initial.live.charges._replace(lkey=key)
        state=initial._replace(live=initial.live._replace(charges=charges))
        clone=key.clone()
        control=s.ablate(state)
        masked=control.live.charges.lkey
        self.assertIs(control.body,state.body)
        self.assertIs(control.live.held,state.live.held)
        keep=torch.ones(key.shape[1],dtype=torch.bool)
        for cut in (t.PREVIOUS,d.BASE):
            keep[cut:cut+t.CONTACTS]=False
        self.assertTrue(torch.equal(masked[:,keep],key[:,keep]))
        self.assertFalse(masked[:,~keep].any())
        self.assertTrue(torch.equal(key,clone))
        other=ex.remove(charges,"cat","signet")
        self.assertEqual(other.lkey.count_nonzero(),key.count_nonzero()-4*t.SITES*t.VOCAB)
        for start in (t.PREVIOUS,d.BASE):
            self.assertTrue(torch.equal(other.lkey[:,start:start+t.SITES*t.VOCAB],
                                          key[:,start:start+t.SITES*t.VOCAB]))
        self.assertTrue(torch.equal(key,clone))
        with self.assertRaises(AssertionError):
            s.ablate(initial)

    def test_identical(self):
        def make(keys):
            return dict(config=dict(seed=3),model={k:torch.ones(1) for k in keys})
        base=make(("old","inbox"))
        a=make(("old",)+js.READ+js.LAG)
        b=make(("old",)+js.READ+js.START)
        a["model"][js.LAG[0]]=torch.zeros(3362)
        b["model"][js.START[0]]=torch.zeros(8228-len(js.START)+1)
        model,count,_=js.merge(base,a,b)
        self.assertEqual(count,[1,1,8])
        self.assertEqual(set(model),set(base["model"])|set(a["model"])|set(b["model"]))
        self.assertIs(assembly.architecture("rehearse_signet"),s.Signet)
        b["model"][js.READ[0]].zero_()
        with self.assertRaises(ValueError):
            js.merge(base,a,b)

    def test_opposite(self):
        panels=list(ex.histories())
        self.assertEqual(panels,list(ex.histories()))
        self.assertEqual(len(panels),6)
        names={x for p in panels for key in ["old","new"] for x in p[key]}
        self.assertEqual(len(names),96)
        self.assertFalse(names.intersection(x for _,_,group in w.practice() for x in group))
        for pack in panels:
            for i in range(0,6,2):
                a,b=pack["conditions"][i:i+2]
                self.assertTrue(a["desired"] and not b["desired"])
                for x,y in zip(a["lines"],b["lines"],strict=True):
                    self.assertEqual(x[:a["before"]-3],y[:b["before"]-3])
                    self.assertNotEqual(x,y)


if __name__=="__main__":
    unittest.main()
