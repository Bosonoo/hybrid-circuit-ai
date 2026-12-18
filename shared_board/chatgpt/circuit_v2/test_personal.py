"""One transition, sensory invariance and local personal contact checks."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_center import Centered
from alias_memory import address,association,inspect,ROWS,archive,with_archive
import checkpoint as ck
import contract as io
from flow import Flow
from local_word import Field
from prism import Glass,Prism
from rimlight import ShadeWell
import twin
import world


class Binding(unittest.TestCase):
    def setUp(self):
        self.field=twin.Twin()
        self.x=torch.ones((5,48))
        self.y=self.x.clone()
        self.y[:,27]=-1.
        self.one,self.two=twin.contacts(self.x),twin.contacts(self.y)
        self.a=torch.tensor([[.1,.3,.5]]).expand(5,-1)
        self.b=1.-self.a
        self.yes=torch.ones(5,1,dtype=torch.bool)
        self.no=~self.yes

    def test_different_word_with_same_short_address(self):
        f=self.field
        empty=f.empty(self.one)
        self.assertTrue(torch.equal(address(self.x),address(self.y)))
        self.assertFalse(torch.equal(self.one,self.two))
        prev=association(empty,address(self.x),self.a,self.yes)
        self.assertTrue(inspect(prev,address(self.y))[0].all())
        one=f.acquire(empty,self.one,self.a,self.yes,self.no)
        self.assertFalse(f.response(one,self.two)[0].any())
        extra=f.acquire(one,self.two,self.b,self.yes,self.no)
        for key,pigment in ((self.one,self.a),(self.two,self.b)):
            found,colour,_,_=f.response(extra,key)
            self.assertTrue(found.all())
            self.assertTrue(torch.allclose(colour,pigment,atol=.03))
        changed=f.acquire(extra,self.two,self.a,self.yes,self.no)
        self.assertTrue(torch.equal(f.response(extra,self.one)[1],f.response(changed,self.one)[1]))

    def test_batch_and_permissions(self):
        f=self.field
        empty=f.empty(self.one)
        yes=self.yes.clone()
        yes[::2]=False
        s=f.acquire(empty,self.one,self.a,yes,self.no)
        self.assertEqual(float(s[::2].abs().sum()),0.)
        self.assertTrue(torch.equal(f.response(s,self.one)[0],yes))
        s=f.acquire(s,self.two,self.b,self.yes,self.no)
        self.assertTrue(torch.equal(s,f.acquire(s,self.one,self.b,self.no,self.no)))
        used=f.acquire(s,self.one,self.b,self.no,self.yes)
        old,credit,tail=twin.unpack(s)
        value,more,residue=twin.unpack(used)
        self.assertTrue(torch.equal(old,value) and torch.equal(tail,residue))
        self.assertTrue((more[1::2,0]>credit[1::2,0]).all())
        self.assertTrue(torch.equal(s[::2],used[::2]))
        self.assertTrue(torch.equal(used,f.acquire(used,self.one,self.a,self.no,self.yes)))

    def test_capacity_and_reuse(self):
        f=self.field
        w=f.empty(self.one)
        for i in range(17):
            s=self.x.clone()
            s[:,i]=-1.
            k=twin.contacts(s)
            if i==0:
                first=k
            if i==1:
                second=k
            if i>1:
                w=f.acquire(w,first,self.b,self.no,self.yes)
            w=f.acquire(w,k,self.a,self.yes,self.no)
        self.assertTrue(f.response(w,first)[0].all())
        self.assertFalse(f.response(w,second)[0].any())
        self.assertEqual(w.shape,(5,24,90))
        self.assertEqual(twin.LIMIT,1840)
        self.assertEqual(Field(16).empty(self.one).numel(),w.numel())
        self.assertEqual(Field(64).empty(self.one).numel(),5*65*90)

    def test_dispatch(self):
        self.assertIs(Prism.spectral,ShadeWell.spectral)
        self.assertIs(Prism.current,Flow.current)
        self.assertIs(Glass.tick,Centered.tick)
        self.assertIs(Prism.attend,Centered.attend)
        self.assertIs(Prism.predict,Centered.predict)

    @torch.no_grad()
    def test_blank_and_opaque_labels(self):
        ck.initialise(1)
        net=Prism(1).eval()
        st=net.initial(5)
        w=self.field.acquire(archive(st),self.one,self.a,self.yes,self.no)
        st=with_archive(st,w)
        original=w.clone()
        scenes=world.make(14611157,[world.EMPTY]*5,"cpu","dev")
        o=world.picture(scenes,scenes.kind,io.rest(scenes.start))
        body=io.rest(scenes.start)
        for _ in range(4):
            old=st
            voltage,st,_=net.tick(o,st)
            self.assertTrue(torch.equal(archive(st),original))
            raw=io.propose(voltage,body)
            self.assertFalse(raw.buttons.any() or raw.keys.any())
            self.assertTrue(torch.equal(st.charges.links,old.charges.links))
            self.assertEqual(ck.differences(net.tick(o,old)[:2],(voltage,st)),0.)


if __name__=="__main__":
    unittest.main()
