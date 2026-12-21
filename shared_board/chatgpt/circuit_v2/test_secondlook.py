"""Checks on SECONDLOOK scoring, stops, swaps, ineligible cases and active writes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from secondlook_measure import (EVENTS,grade,compare,flat,outcomes,totals,targets,ORIGINS,
                                POLICIES,VIEWS)
from secondlook_run import exchange
from coda_cases import ENDS


class Tests(unittest.TestCase):
    def test_forks(self):
        def state(t):
            return ((torch.tensor([8]),),tuple(torch.tensor([t+i if i!=3 else 0]) for i in range(6)))
        active=dict(ordinary=state(7),learned=state(16))
        for a in ORIGINS:
            for b in ORIGINS:
                z=exchange(active,a,b)
                self.assertEqual(z[0][0].item(),8)
                self.assertEqual([q.item() for q in z[-1]],[
                    {"ordinary":7,"learned":16,"zero":0}[a],17,18,0,
                    {"ordinary":11,"learned":20,"zero":0}[b],21])
        active["ordinary"][-1][3].fill_(1)
        with self.assertRaises(AssertionError):
            exchange(active,"zero","zero")

    def test_first(self):
        self.assertEqual(compare([4,3],[4,3]),-1)
        self.assertEqual(compare([9,4,3],[9,3]),1)
        t=targets(dict(hero="F",changed="S",second=2),"replace",0)
        x=grade("F"+ENDS[0],True,[5,3],t,[5,9,3])
        self.assertEqual((x["name"],x["other"],x["short"],x["over"]),(0,1,1,0))
        y=grade("S"+ENDS[2],False,[9,11],t,[9,3])
        self.assertEqual((y["name"],y["goal"],y["over"]),(1,0,1))
        self.assertEqual(grade(t["goal"],True,[4,3],t,[8,3])["goal"],1)

    def test_keeps_ineligible(self):
        source=dict(opened=dict(accepted=0),events={})
        result={e:dict(eligible=0) for e in EVENTS}
        for e in EVENTS:
            source["events"][e]=dict(action=2,plans={k:dict(reply=dict(route=3,state="r",text="q"),hold=0)
                                                   for k in POLICIES})
        assert flat(result,source,0)==[]
        rows=[]
        for j in range(32):
            q,t=outcomes(result,source,[],j)
            self.assertEqual(t,[])
            rows.extend(q)
        summary=totals(rows,[])
        self.assertTrue(all(y["n"]==16 and not y["eligible"] and not y["check"] for y in summary["natural"]))

    def test_harm(self):
        original={"events":{}}
        records={}
        views=[]
        for e in EVENTS:
            original["events"][e]=dict(plans={k:dict(reply=dict(route=int(k=="learned")*3,
                         text="text",state="start"),hold=0) for k in POLICIES})
            records[e]=dict(eligible=1,forecasts={k:dict(grade=dict(goal=1)) for k in POLICIES})
            for b in ORIGINS:
                for t in ORIGINS:
                    for v in VIEWS:
                        views.append(dict(event=e,bank=b,recent=t,view=v,right=int(t=="ordinary"),
                                alternate=0,swap_goal=0,wait=int(v=="blank"),name=1,ending=0,write=0))
        q,s=outcomes(records,original,views,1)
        self.assertEqual(sum(y["spoiled"] for y in q),4)
        self.assertEqual(sum(y["recovered"]*y["selected"] for y in s),3)
        self.assertTrue(all(y["correct"]==(y["policy"]=="ordinary") for y in q))


if __name__=="__main__":
    unittest.main()
