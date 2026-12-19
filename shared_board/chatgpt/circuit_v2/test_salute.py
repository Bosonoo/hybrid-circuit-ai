"""Controlled contrast, silence and the edge between response and spelling."""
import unittest
import torch
import assembly
import contract as io
import fit_case
import keyworld
import penpal_scores
import salute as s


class TestCase(unittest.TestCase):
    def test_target_is_a_physical_edge(self):
        class Table:
            teacher=torch.tensor(keyworld.matrix()[1])
            labels=keyworld.Deck.labels
        cool=torch.zeros(6,io.K+4)
        cool[1:3,io.K]=1
        cool[3,0]=1
        cool[4,io.K]=1
        chars=torch.tensor([ord(q)-32 for q in "KKnKXn"])
        key,mods=fit_case.targets(Table(),cool,chars)
        self.assertEqual(key.tolist(),[0,11,0,0,24,14])
        self.assertEqual(mods[:,0].tolist(),[1,1,0,0,1,0])
        self.assertFalse(mods[:,1:].any())

    def test_detectors(self):
        def turn(x,y):
            return [dict(voltage=x,seen=y,generated=True,exact=x==y)]
        p=penpal_scores.transfer(dict(turns=[turn("Kx","KX"),turn("Aa","A"),turn("N","N")]))
        self.assertEqual((p["same"],p["case_only"],p["other"]),(1,1,1))
        self.assertEqual((p["generated"],p["printed"],p["delivered"]),(3,1,1))
        self.assertEqual(len(set(fit_case.messages())),24)


class TestSalute(unittest.TestCase):
    def test_unique_nonempty_change(self):
        old=torch.zeros(5,s.K,8,65)
        old[:,3,0,4]=1.
        new=old.clone()
        new[1:3,3,1,1]=1.
        new[2,4,0,2]=1.
        new[3]=0.
        new[4,2,0,1]=.3
        pulse=s.changed(old,new)
        target=torch.zeros_like(pulse)
        target[1,3]=1.
        self.assertTrue(torch.equal(pulse,target))

    @torch.no_grad()
    def test_hold_launch_read_unsupported_end(self):
        self.assertIs(assembly.architecture("rehearse_salute"),s.Salute)
        head=s.t.Sustain()
        head.response[2,8,-1]=1.
        pulse=torch.eye(6)[2:3].clone().expand(3,-1)
        valid=torch.tensor([True,False,True])
        voice=torch.zeros(3,65)
        voice[:,5]=1.
        line=torch.eye(65)[:1].expand(3,-1)
        trace=torch.zeros(3,s.t.WINDOW)
        empty=torch.zeros(3,1)
        def step(state,when,mark=voice,force=empty):
            return s.reply(state,pulse,when,trace,mark,valid,voice,force,head)
        pending,_,power=step(torch.zeros_like(pulse),empty,line)
        self.assertFalse(power.any())
        self.assertEqual(pending[:,2].tolist(),[1.,0.,1.])
        still,_,power=step(pending,empty)
        self.assertTrue(torch.equal(still,pending))
        spoken,drive,power=step(pending,empty+1)
        self.assertEqual(spoken[:,2].tolist(),[-1.,0.,-1.])
        self.assertEqual(drive.argmax(1).tolist(),[8,5,8])
        self.assertEqual(power[:,0].tolist(),[1.,0.,1.])
        held,_,_=step(-pulse,empty+1)
        self.assertTrue(torch.equal(held,-pulse))
        after,drive,power=step(spoken,empty,force=empty+1)
        self.assertFalse(after.any())
        self.assertTrue(torch.equal(drive,voice))
        self.assertTrue(torch.equal(power,empty+1))
        head.response.zero_()
        after,drive,power=step(spoken,empty)
        self.assertFalse(after.any())
        self.assertTrue(torch.equal(drive,voice))
        self.assertFalse(power.any())
