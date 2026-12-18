"""Check the sealed text split, event sender and proof of local order."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from torch.nn import functional as F
from fit_say import cases,output,series
from fit_local_order import CHALLENGE,apply,teach,trace
from local_order import (Continuation,Deliberate,SKETCH,connection,
                         restrict,sketch)
import paper_window as paper
from say import PORTS
import say_challenge
import say_overlap
import say_school as words
from speak_light import NEURONS


class Order(unittest.TestCase):
    def test_distinct_decks(self):
        all_sets=cases()
        last=say_challenge.build()
        self.assertEqual(words.fingerprint(last),CHALLENGE)
        self.assertEqual(len(last),1024)
        self.assertTrue(all(row[1]==-1 for row in last))
        self.assertFalse(set(last)&set(sum(all_sets.values(),[])))
        self.assertEqual(len(say_overlap.boundaries("Yes, use it.")),4)

    def test_local_order_cannot_create_permission(self):
        buf=torch.zeros(5,NEURONS)
        for mask in ([0.,0.],[1.,0.],[0.,1.],[1.,1.]):
            buf[:,-2:]=torch.as_tensor(mask)
            v=apply(torch.arange(5),buf)
            self.assertEqual(v.tolist(),[0,4 if mask[0] else 1,4 if mask[1] else 2,3,4])

    @torch.no_grad()
    def test_first_unsupported_event_is_remembered(self):
        policy=Continuation()
        x=torch.randn(2,PORTS)
        s=torch.zeros(2,NEURONS)
        a=sketch(x)
        signal=connection(a*0.,a)
        policy.directions[0,0]=signal[0]
        z=policy(x,s)
        self.assertEqual(z[0,-2:].tolist(),[0.,1.])
        self.assertEqual(z[1,-2:].tolist(),[1.,1.])
        policy.directions[1,0]=connection(a,a)[1]
        z=policy(x,z)
        self.assertTrue(torch.equal(z[1,:SKETCH],a[1]))
        self.assertEqual(z[1,-2:].tolist(),[1.,1.])

    @torch.no_grad()
    def test_online_and_packed_voltages(self):
        net=Deliberate(1).eval()
        pad=paper.Pad("cpu")
        rows=[("Yes, use it.",1,-1,-1),("Go ahead.",1,-1,-1),
              ("Keep the old one.",2,-1,-1),("No, keep it.",2,-1,-1)]
        z=series(net,pad,rows)
        teach(net.joined,z)
        drive=trace(net.joined,z)
        self.assertTrue(torch.equal(apply(z.label,drive),z.label))
        s=net.initial(4)
        s.pause.pending.fill_(1.)
        s.pause.talk.offer[:,0]=1.
        zero=torch.zeros(4,1,dtype=torch.bool)
        back=torch.zeros(4,65)
        lengths=torch.tensor([len(q) for q,*_ in rows])
        m=int(lengths.max())
        codes=torch.tensor([pad.encode(q)+[0]*(m-len(q)) for q,*_ in rows])
        for j,k in enumerate(codes.unbind(1)):
            local,r,_=net.discuss(s,F.one_hot(k,66).float(),(lengths>j)[:,None],
                           zero,zero,back,~zero)
            s=s._replace(pause=s.pause._replace(talk=r))
        self.assertTrue(torch.equal(r.voice,drive))
        expected=output(net.sentence,z.drive,z.length)
        self.assertLess(float((expected-net.sentence.outlet(r.line)).abs().max()),1.e-6)
        blank=net.discuss(s,torch.zeros(4,66),zero,zero,zero,back,zero)[1]
        self.assertEqual(float(blank.voice.abs().max()),0.)
        self.assertTrue(torch.equal(blank.offer,r.offer))


if __name__=="__main__":
    unittest.main()
