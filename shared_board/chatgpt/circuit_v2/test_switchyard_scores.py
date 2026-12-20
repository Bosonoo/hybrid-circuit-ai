"""SWITCHYARD. Require every score and include the negative twins."""
import unittest
from copy import deepcopy
from switchyard_scores import compare,judgement,pair_count,NEW,VIEWS


def choices():
    return dict(joint=40,**{v:dict(n=48,waits=48,exact=44,pairs=20,held_wrong=0) for v in VIEWS})


class Scoring(unittest.TestCase):
    def test_pair_count(self):
        y=[dict(exact=i%2==0) for i in range(96)]
        z=deepcopy(y)
        z[0]["exact"]=0
        z[-1]["exact"]=1
        self.assertEqual(pair_count(y,z),47)

    def test_matched_control(self):
        x,y,z=choices(),choices(),choices()
        for view in ("late","rear","reverse"):
            y[view]["exact"]=z[view]["exact"]=32
        self.assertEqual(compare(x,y,z)["specific"],1)
        z["late"]["exact"]=33
        self.assertEqual(compare(x,y,z)["specific"],0)
        self.assertEqual(compare(x,y,z)["improvement"],1)
        x["reverse"]["held_wrong"]=1
        self.assertEqual(compare(x,y,z)["improvement"],0)

    def test_safety_and_both_orders(self):
        x=choices()
        draw={v:dict(**x[v],paint2=1,delivered=44,complete_pairs=20,bad_moves=0,bad_pressure=0,
             cancels=48,copies=48,attempts=48,stuck=0,stray=0,timeout=0) for v in NEW}
        self.assertEqual(judgement(x,draw)["passed"],1)
        for k in ("bad_moves","bad_pressure","stuck","stray","timeout"):
            q=deepcopy(draw)
            q["rear"][k]=1
            self.assertEqual(judgement(x,q)["passed"],0)
        x["joint"]=39
        self.assertEqual(judgement(x,draw)["passed"],0)
