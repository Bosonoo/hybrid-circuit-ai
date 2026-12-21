"""Tests for the scope and direction of the recent score tables."""
import unittest
from collections import defaultdict
from rails_scores import paired,contrast,decide,BODIES,LEVELS,PLANS,targets
from dilution_scores import rule,ARCHIVE,LONG
from steward_scores import complete,ruling
from steward_cases import TESTS,VIEWS


def visits():
    return {(j,v):dict(proposed=1,eligible=1,distinct=1,visible=1,reached=1,passed=1,unsafe=0,
             result=1,signal=1,applied_edges=1,raw_edges=1,code=6,first=30,
             any_contact=1,held=0,selected=1,applied=1,miss=0) for j in targets() for v in PLANS}


class Gates(unittest.TestCase):
    def test_name_is_not_enough(self):
        first=dict(proposed=0,eligible=1,distinct=1,visible=1,reached=1,passed=0,unsafe=1)
        self.assertEqual(paired(first,first,"fresh")["follow"],0)
        self.assertEqual(paired(first,first,"transfer")["follow"],1)
        self.assertEqual(paired(first,{**first,"eligible":0},"transfer")["follow"],0)

    def test_first_tick_and_label(self):
        before,after=visits(),visits()
        j=targets()[0]
        before[j,"fresh"].update(first=-1,reached=0,passed=0)
        changed=contrast(before,after)
        self.assertEqual((changed["repairs"],changed["first_tick"],changed["held_out"]),(1,1,1))
        x={(k,n):visits() for k in BODIES for n in LEVELS}
        x["rc",8][j,"normal"].update(passed=0)
        t=defaultdict(list)
        t["files"]=[dict(seed=1,hand="rails",checks=1,peak_state=0,peak_action=0) for _ in LEVELS]
        stats={p:dict(pass_all=1,correct=36,both=36,prior=35 if p==("rc",8) else 36,
                    excess=0,forbidden=0,unsafe=0,held=0,stale=0) for p in x}
        decide(t,1,{"calibration":{"state":0,"action":0}},x,stats)
        self.assertEqual(t["decisions"][0]["recovered"],1)
        self.assertEqual(t["decisions"][0]["alternative"],1)
        self.assertTrue(all("first_tick" in r and "first" in r for r in t["changes"]))

    def test_retention_is_not_accuracy(self):
        d={(k,v):dict(correct=60,completed=14,speculated=0,adopted=24,
            median_keep=.8,mean_keep=.7,changed=0)
            for k in (*map(str,LONG),*ARCHIVE) for v in ("raw","scale","replica")}
        new=d["56","scale"]
        new.update(correct=69,completed=20,median_keep=.99)
        test=lambda: rule(d,"local","onceballadlarge",1)
        self.assertEqual((test()["change"],test()["task"]),(1,1))
        new.update(speculated=2)
        self.assertEqual((test()["change"],test()["task"]),(0,0))
        self.assertEqual(test()["retention_prediction"],1)
        new.update(speculated=0)
        d["other","scale"].update(changed=1)
        self.assertEqual(test()["change"],0)

    def test_instruction_gate(self):
        rows=[dict(correct=1,replacement=0) for _ in range(192)]
        self.assertEqual(complete(rows)["full"],24)
        for j in range(2,192,8):
            rows[j].update(correct=0,replacement=1)
        r=complete(rows)
        self.assertEqual((r["full"],r["apply"],r["adopted"],r["collateral"]),(0,24,24,0))
        scores={(a,p):dict(correct=90,full=15,adopted=0,apply=24,sets=12,n=48,original=48)
             for p in (*ARCHIVE,*TESTS) for a in VIEWS}
        for k in ("reworded","absent"):
            scores["row",k].update(full=22)
        self.assertEqual(ruling(scores,"row")["mechanism"],1)
        scores["rotate","reworded"].update(full=21)
        self.assertEqual(ruling(scores,"row")["mechanism"],0)
        self.assertEqual(ruling(scores,"row")["skill"],1)
        scores["row","absent"].update(adopted=1)
        self.assertEqual(ruling(scores,"row")["skill"],0)


if __name__=="__main__":
    unittest.main()
