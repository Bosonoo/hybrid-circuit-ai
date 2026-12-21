"""No trained writer or private materials. Synthetic and exact small cases."""
from pathlib import Path
from itertools import combinations
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import countersign as c
from test_tollgate import KEYS
import numpy as np


class Check(unittest.TestCase):
    def test_precommit(self):
        self.assertEqual(c.BITS,"cec3c8ed5dca764a792c38e08609cfad144b51705ce261ecec5b375a9675a778")
        self.assertEqual(c.first(dict(ids=[],reason="end")),3)
        held=c.trace([24,32,49])
        np.testing.assert_array_equal(held,.5*c.CODE[24]+.25*c.CODE[32]+.125*c.CODE[49])
        for tail in ([],[17,15],[3]):
            self.assertEqual(c.first(dict(ids=[24]+tail)),24)
        self.assertEqual(c.alignment(c.trace([]),24),0.)
        self.assertEqual(c.alignment(c.trace([24]),24),1.)

    def test_reassign(self):
        for i in (1,2,3):
            deck=c.scramble(i)
            self.assertEqual(set(deck.keys()),set(deck.values()))
            for key,u in deck.items():
                self.assertNotEqual(key,u)
                self.assertEqual(key[1]%4,u[1]%4)

    def test_no_future_or_peer(self):
        inputs={str(d):{"opening":[dict(ids=[12+d]) for _ in range(12)]} for d in (0,1)}
        actions={f"{d}{s}{r}{t}{q}":{"answers":{"direct":[dict(ids=[12,15]) for _ in range(12)]}}
                 for d,j,s,r,t,q in KEYS}
        scores=c.evidence(KEYS,inputs,actions,1)
        for u in inputs["1"]["opening"]:
            u["ids"]=[99]
        for act in actions.values():
            for u in act["answers"]["direct"]:
                u["ids"]=[12,32]
            act["answers"]["own"]="blocked"
        new=c.evidence(KEYS,inputs,actions,1)
        np.testing.assert_array_equal(new[:288,0],scores[:288,0])
        self.assertTrue(np.any(new[:288,2]!=scores[:288,2]))

    def test_bounds(self):
        effect=[-1,0,0,1,1,1,-1,1]
        choices=[1,0,0,1,0,0,0,1]
        def index(row):
            return 4*row[0]+2*row[2]+row[3]
        rec=[dict(direct=int(effect[index(u)]<0),own=int(effect[index(u)]>0)) for u in KEYS]
        bound=c.bounds(KEYS,rec,[choices[index(u)] for u in KEYS])
        all_counts=[2+sum(effect[k] for k in arr) for arr in combinations(range(8),3)]
        self.assertEqual(len(bound),72)
        for b in bound:
            self.assertEqual(b["perfect"],6)
            self.assertEqual(b["fixed"],max(all_counts))
            self.assertEqual(b["random"],sum(all_counts)/len(all_counts))
            self.assertEqual(b["raw"],3)
            self.assertTrue(b["selective"])

    def test_matched_control(self):
        g=np.random.default_rng(43839)
        x=g.normal(size=(len(KEYS),7))
        z=g.normal(size=(len(KEYS),3))
        y=g.choice([-1,0,1],len(KEYS))
        fits=c.practice(KEYS,x,z,y)
        outputs=c.predict(x,z,fits)
        classic=c.old.decide(x,c.old.learn(x,y,KEYS,1))
        np.testing.assert_allclose(classic["both"],outputs["seven"],atol=1e-10,rtol=1e-10)
        z[:,2]=z[:,0]
        check=c.predict(x,z,fits)
        np.testing.assert_array_equal(check["joint"],outputs["joint"])
        np.testing.assert_array_equal(check["exchanged"],check["joint"])


if __name__=="__main__":
    unittest.main()
