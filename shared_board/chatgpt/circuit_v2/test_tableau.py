import unittest
import numpy as np
import torch

import tableau_cell as c
import tableau_world as w
import tableau_train as t
import tableau_run as r
from parcel_world import optical
from parcel_cell import State


class FilmTest(unittest.TestCase):
    def test_paired_endpoints_and_first_commit(self):
        bank=np.zeros((2,95,16,8),np.uint8)
        for d in w.groups():
            src=w.base(bank,d,(27,20))
            for u,alias,other in ((0.,"destination","source"),(1.,"source","destination")):
                a=w.draw(src,d,"original",u)
                self.assertTrue(np.array_equal(a,w.draw(src,d,alias,u)))
                self.assertFalse(np.array_equal(a,w.draw(src,d,other,u)))
                keys=c.patches(a)
                self.assertEqual(keys.shape,(5,576))
                self.assertEqual((keys.max(-1)>0).sum(),3)
                self.assertEqual(c.lights(a).shape,(46,184))
            for v in w.VARIANTS:
                self.assertEqual(len(set(w.cast(d,v,i) for i in range(5))),5)

    def test_questions(self):
        for d in w.groups():
            for k in range(5):
                s=w.prompt(d,k)
                self.assertTrue(np.array_equal(c.letters([ord(a)-32 for a in s]),optical(s)))
                self.assertIn(w.OBJECTS[d["shapes"][k//2]],s)
        self.assertIsNone(c.letters([100]))
        self.assertIsNone(c.letters([65]*11))
        self.assertIsNone(c.letters(None))

    def test_white_patches_and_reordering(self):
        eye=c.Light()
        x=torch.zeros((2,5,576))
        names=torch.randint(0,26,(2,5,3))
        b=torch.randn(2,64,96)
        q=torch.zeros((2,1))
        u,key,gain=eye.write(x,names,q,b)
        self.assertTrue(torch.equal(b,u))
        self.assertFalse(key.any() or gain.any())
        x[:,1:4,251:278]=.6
        ref,key,gain=eye.write(x,names,q,b)
        flipped=eye.write(x.flip(1),names.flip(1),q,b)[0]
        self.assertTrue(torch.allclose(ref,flipped,atol=1e-6))
        self.assertFalse(torch.equal(ref,b))
        self.assertTrue(torch.isfinite(ref).all())

    def test_scoring_and_heldout(self):
        labels=w.PRACTICE
        self.assertTrue(set(labels).isdisjoint(w.HELD))
        school=t.Lessons(t.datasets(),2)
        same=t.Lessons(t.datasets(),2)
        x,y,z,g=school.next()
        self.assertEqual(x.shape,(64,2,5,576))
        self.assertTrue(torch.equal(x,same.next()[0]))
        self.assertTrue(torch.all((x.amax(-1)>0).sum(2)==3))
        self.assertTrue(torch.all((y==g[:,None]).all(-1).sum(-1)==1))
        take=dict(still=True,held=True,repeated=False,fault=0)
        self.assertTrue(r.outcome([take],[dict(passed=True)]))
        self.assertFalse(r.outcome([dict(take,repeated=True)],[dict(passed=True)]))
        self.assertFalse(r.outcome([take],[dict(passed=False)]))


if __name__=="__main__":
    unittest.main()
