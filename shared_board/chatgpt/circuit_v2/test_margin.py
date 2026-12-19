"""Prove hidden-document invariance and actual display distinctions before fitting."""
import unittest
from collections import Counter
from types import SimpleNamespace
import torch
from typeset import prototypes,shape_signs
from bookmark_trial import alter
from margin_cases import marker,cases
from margin_sheet import Frame,Margin,Pages,install,page
from bookmark_sheet import strip


class Tests(unittest.TestCase):
    def test_deck(self):
        self.assertEqual(marker(),"dc713087f53576697c59ac27e1dc817919c035baeb74e0303567e0d619cb7f43")
        self.assertEqual(Counter(r["initial"] for r in cases()),Counter({i:8 for i in range(4)}))
        for i,r in enumerate(cases()):
            twin=list(cases())[i^1]
            self.assertNotEqual(twin["note"].split()[0],r["note"].split()[0])
            self.assertEqual(twin["note"].split()[1:],r["note"].split()[1:])

    def test_no_sneak(self):
        n=32
        dev=Pages("cpu",n)
        panel,_=dev.render([r["colour"] for r in cases()],"clean")
        fake=SimpleNamespace(start_sheet=lambda n:SimpleNamespace(initiated=torch.zeros(n),busy=torch.zeros(n)))
        z=torch.full((n,),2)
        texts=[(r["aside"],r["note"]) for r in cases()]
        s=install(dev.start(fake,z),texts)
        with self.assertRaises(ValueError):
            install(s,texts)
        def photo(state,mode="self"):
            return dev.see(panel,state,mode)[0]
        def checkhidden(state):
            self.assertTrue(torch.equal(photo(state).pixels,photo(alter(state,"twin")).pixels))
        checkhidden(s._replace(screen=z+1))
        s=s._replace(world=s.world._replace(step=s.world.step+2))
        for i in [0,1,2]:
            checkhidden(s._replace(screen=z*0+i))
        a=s._replace(screen=z+1)
        t=alter(a,"twin")
        self.assertIs(a.world,t.world)
        dev.snapshot=t.counts[:,1].clone()
        old=Frame.panes(None,photo(a))
        self.assertTrue(torch.equal(old[0].pixels,Frame.panes(None,photo(t))[0].pixels))
        self.assertTrue(torch.equal(old[1],Frame.panes(None,photo(t,"covered"))[1]))
        bank=prototypes(torch.cat((dev.atlas[:2],shape_signs()[1][None,None].expand(2,1,16,8)),1))
        chars,good=strip(old[1],bank)
        self.assertTrue(good.all())
        self.assertTrue(torch.equal(chars,t.lines[:,1,-16:]))
        for state in (a,t):
            obs=photo(state)
            values,good=page(obs.pixels[:,0,:,128:],bank)
            self.assertTrue(good.all())
            self.assertTrue(torch.equal(state.lines[:,1],values))
            self.assertTrue((values[0::2]!=values[1::2]).any(1).all())
            self.assertTrue(torch.equal(obs.pixels[0::2,:,:,:128],obs.pixels[1::2,:,:,:128]))
        self.assertFalse(page(photo(t,"covered").pixels[:,0,:,128:],bank)[0].any())
        t.counts[:,1]+=1
        t.lines[:,1,-1]=61
        visible,valid=page(photo(t,"covered").pixels[:,0,:,128:],bank)
        self.assertTrue(valid.all() and (visible[:,-1]==61).all())
        self.assertFalse(visible[:,:-1].any())
