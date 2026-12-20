from pathlib import Path
import unittest
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import truepoint_scores as s
from compass_world import make


class Replay(unittest.TestCase):
    def test_cohort(self):
        def effect(n,den=100):
            rows=[dict(arm="fixture",seed=i,mode="held",route="side",reasonable=1,screen=0,
                       eligible_a=den,eligible_b=den,gain_a=n,gain_b=6) for i in (1,2,3)]
            self.assertFalse(list(s.effects(rows[:2])))
            return next(s.effects(rows))["effect"]
        self.assertEqual(effect(4),0)
        self.assertEqual(effect(5),1)
        self.assertEqual(effect(5,101),0)

    def test_empty_contact(self):
        w=make("practice",1,1)
        c=s.Display(w)
        j=c.horizon
        w["start"][:]=[30,24]
        cmd=np.zeros((c.length,c.n,3))
        trace=dict(commands=cmd,answer=np.tile(w["answer"],(c.length,1)),place=w["side"][None],
             current=np.eye(6)[w["answer"]][None])
        bits,winner=s.mark(w,trace)
        self.assertTrue(bits["silence"].all())
        cmd[j,:,2]=.95
        bits,_=s.mark(w,trace)
        self.assertTrue(bits["air"].all() and not bits["proper"].any())
        w["start"][:]=w["positions"][np.arange(c.n),1-w["side"]]
        bits,_=s.mark(w,trace)
        self.assertTrue(bits["opposite"].all() and not bits["air"].any())


if __name__=="__main__":
    unittest.main()
