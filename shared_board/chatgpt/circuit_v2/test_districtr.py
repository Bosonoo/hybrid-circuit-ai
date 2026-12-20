"""Check that exploration does not decide the response."""
import unittest
import numpy as np
from district_world import BATCH,BUTTONS,POWER,Scene,practice
from districtr_run import exploration,apply_guide


class Practice(unittest.TestCase):
    def test_fade(self):
        for seed in (1,2,3):
            for k,n in [(1,24),(600,24),(800,12),(1000,0),(1200,0),(1201,24),(1400,24),
                        (1460,12),(1520,0),(1600,0)]:
                ids=exploration(seed,k)
                self.assertTrue(np.array_equal(ids[::2],ids[1::2]))
                self.assertEqual(int((ids>=0).sum()),n)
                self.assertEqual(int((ids==0).sum()),n//2)
                self.assertTrue(np.array_equal(ids,exploration(seed,k)))

    def test_inputs(self):
        data=practice(2,100)
        cam=Scene(data)
        guide=exploration(2,100)
        raw=np.random.default_rng(10).uniform(-1,1,(BATCH,3)).astype(np.float32)
        a=apply_guide(cam.xy,raw,guide,cam.lesson()[2])
        self.assertTrue(np.array_equal(a,raw))
        cam.t=cam.horizon
        b=apply_guide(cam.xy,raw,guide,cam.lesson()[2])
        data["side"]=1-data["side"]
        data["answer"]=5-data["answer"]
        c=apply_guide(cam.xy,raw,guide,cam.lesson()[2])
        self.assertTrue(np.array_equal(b,c))
        self.assertTrue(np.array_equal(raw[:,2],b[:,2]))
        self.assertTrue(np.array_equal(raw[guide<0],b[guide<0]))
        self.assertLessEqual(np.abs(b).max(),1.)
        for _ in range(11):
            raw*=0.
            cam.apply(apply_guide(cam.xy,raw,guide,cam.lesson()[2]))
        self.assertTrue(np.array_equal(cam.xy[guide>=0],BUTTONS[guide[guide>=0]]))

if __name__=="__main__":
    unittest.main()
