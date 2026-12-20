"""Local-only numerical checks. No private study inputs or fit claims."""
from copy import deepcopy
import unittest

import torch

from orchard_cases import mark,extra,reserved
from orchard_pack import alternatives,compile_turn
from orchard_train import (GAP,VIEWS,opposition,purpose,ANSWER,GOLD,FACT,EDGE,
                           CODE,make,detached)
from spindle_train import purpose as original


class Character:
    """Trivial codec with whitespace, used to test first-unequal marking."""
    def encode(self,s):
        class Token:
            ids=[ord(c) for c in s]
            offsets=[(i,i+1) for i in range(len(s))]
        return Token

    def decode(self,ids):
        return "".join(map(chr,ids))


class Course(unittest.TestCase):
    def test_new_pairs(self):
        self.assertEqual(mark(),"0685cac5124d0e8188102a6755f54391de936106b1c2f864ef50d05023e7e2f3")
        self.assertEqual(len(reserved()),52)
        d=list(extra())
        for x,y in zip(d[::2],d[1::2]):
            self.assertEqual(x["obj"],y["alt"])
            self.assertEqual(x["long"].replace(x["obj"],x["alt"]),y["long"])
            self.assertEqual(x["long"].replace("long","short"),x["short"])

    def test_rival(self):
        a=alternatives(Character(),"Aden Ad. Adena Aden!",{"Aden":"Adler"})
        self.assertEqual([(j,c) for j,c in enumerate(a) if c],[(2,116),(17,116)])
        tok,marks=compile_turn(Character(),"Aden?","Aden.",{"Aden":"Adler"})
        self.assertEqual(len(tok),len(marks))
        self.assertEqual(sum(bool(q) for q in marks),1)
        i=marks.index(116)
        self.assertEqual(tok[i]&CODE,ord("e")+8)
        self.assertTrue(tok[i]&GOLD and tok[i]&ANSWER)
        self.assertTrue(all(q==0 for q in marks[:tok.index(2)+1]))

    def test_same_objective(self):
        rng=torch.Generator().manual_seed(111)
        u=torch.randn((16,40,128),generator=rng,requires_grad=True)
        y=torch.randint(8,128,(16,40),generator=rng)
        y[:,4:]+=ANSWER
        y[:,7]+=GOLD
        y[:,-1]=3|EDGE|ANSWER|FACT
        tags=torch.zeros(40,dtype=torch.long)
        tags[7]=8+((y[3,7]&CODE)-7)%120
        self.assertNotEqual(int(tags[7]),int(y[3,7]&CODE))
        ref,c=original(u,y)
        for mode in VIEWS:
            trial,stats=purpose(u,y,mode,tags*0)
            self.assertTrue(torch.equal(stats,c) and torch.equal(trial,ref))
        before,_=purpose(u,y,"plain",tags)
        self.assertTrue(torch.equal(before,ref))
        loss,_=purpose(u,y,"rival",tags)
        self.assertGreater(float(loss.detach()),float(ref.detach()))
        diff=torch.autograd.grad(loss-before,u)[0]
        self.assertEqual(int(diff.count_nonzero()),2)
        self.assertLess(diff[3,7,y[3,7]&CODE],0)
        self.assertGreater(diff[3,7,tags[7]],0)

    def test_gap(self):
        x=torch.zeros(16,7,64)
        label=torch.full((16,7),19,dtype=torch.long)
        tag=torch.tensor([0,0,0,10,0,0,0])
        x[3,3,19]=GAP
        r=opposition(x,label,tag)
        self.assertEqual(r.count_nonzero(),1)
        self.assertAlmostEqual(float(r.sum()),0.693147,5)
        x[3,3,10]=1.
        self.assertGreater(float(opposition(x,label,tag).sum()),.69)

    def test_restart(self):
        # Real rail and Adam steps on a short CPU fixture, compared bitwise.
        old_threads=torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7868)
                net=make("rail","small",False)
                opt=torch.optim.AdamW(net.parameters(),lr=.00015,foreach=False)
                x=torch.tensor([[1,20,3,2,29,14,3,1]]*4)
                y=torch.tensor([[20,3,2,29|ANSWER|GOLD,14|ANSWER,3|ANSWER,1,83]]*4)
                alt=torch.tensor([0,0,0,18,0,0,0,0])
                def step(s):
                    opt.zero_grad(set_to_none=True)
                    z,h=net(x,s)
                    loss,_=purpose(z,y,"rival",alt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                    return detached(h),z.detach().argmax(-1),loss.detach()
                start,_,_=step(net.initial(4))
                frozen=deepcopy((net.state_dict(),opt.state_dict(),start))
                live=step(start)
                a=deepcopy(net.state_dict())
                net.load_state_dict(frozen[0])
                opt.load_state_dict(frozen[1])
                again=step(frozen[2])
                self.assertTrue(all(torch.equal(v,u) for v,u in zip(live[1:],again[1:])))
                for v,w in zip(live[0],again[0]):
                    self.assertTrue(all(torch.equal(p,q) for p,q in zip(v,w)))
                self.assertTrue(all(torch.equal(a[k],v) for k,v in net.state_dict().items()))
        finally:
            torch.set_num_threads(old_threads)
