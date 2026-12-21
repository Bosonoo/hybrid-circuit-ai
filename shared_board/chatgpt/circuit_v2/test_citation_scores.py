"""Decision boundaries and counterexamples for the two current comparisons."""
from unittest import TestCase
from collections import defaultdict
import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from citation_scores import complete,steps,promotion,ACTIONS,SIZE
from afterimage_scores import isolated,compare_full,ACTIVE,PROBES,QUIET_N


class Memory(TestCase):
    def test_neither_repeats_nor_duplicates_count(self):
        cases={k:[dict(literal=1) for i in range(SIZE)] for k in ACTIONS}
        cases["name"][0]["literal"]=0
        cases["job"][0]["literal"]=0
        cases["consider"][3]["literal"]=0
        groups,pairs=complete(cases)
        self.assertEqual(sum(groups),22)
        self.assertEqual(sum(pairs),10)
        self.assertEqual(steps(cases["name"],cases["consider"]),(1,1,0))
        self.assertEqual(steps(cases["name"],cases["apply"]),(1,0,1))

    def test_blind_transfer_is_distinct_from_mastery(self):
        ref=dict(changed=42,preserved=47,fresh=20,from_restart=1)
        active=dict(changed=41,preserved=46,fresh=26,from_restart=1,passed=1)
        earlier=dict(adopted=1,origins=10,groups=16)
        latest=dict(adopted=1,origins=16,groups=18,pairs=9,follow=18)
        def decision():
            return promotion(active,ref,latest,earlier,(10,4,6),(8,2,6),(5,1,4))
        self.assertTrue(all(decision()[key] for key in ("forecast","together","capable")))
        latest["adopted"]=2
        self.assertFalse(decision()["transfer"])
        latest["adopted"]=1
        latest["follow"]=17
        self.assertFalse(decision()["capable"])
        self.assertTrue(decision()["transfer"])
        active["from_restart"]=0
        self.assertFalse(decision()["transfer"])
        latest["follow"]=18
        self.assertFalse(decision()["capable"])


class Optical(TestCase):
    def test_blocked_proposals(self):
        total=ACTIVE+PROBES+QUIET_N
        a=[dict(visible=0,index=j,recovered=0,ticks=10,checked=0,fork=-1,motion=0,applied=int(j<ACTIVE),
              attempted=int(j<ACTIVE),blocked=0,right=int(j<ACTIVE),held=0,wrong=0,denied=0) for j in range(total)]
        b=[dict(q) for q in a]
        a[2].update(right=0,applied=0,attempted=0)
        self.assertEqual(isolated(a,b)["repairs"],1)
        b[80].update(recovered=1,checked=2,fork=8,blocked=1,attempted=1)
        verdict=isolated(a,b)
        self.assertEqual(verdict["violations"],1)
        self.assertEqual(verdict["correct"],72)
        self.assertFalse(verdict["passed"])

    def test_preserve_denominator(self):
        sample=dict(example=0,step="write",entry=1,closed=0,right=0,unreleased=0)
        a=[sample,dict(sample,example=1)]
        b=[dict(sample,example=1,entry=0,closed=7),dict(sample,example=2),dict(sample,example=3)]
        t=defaultdict(list)
        d=compare_full(t,{},a,b)
        self.assertEqual(d,dict(added=2,dropped=2,net=0,blocked=1,held=0))
        self.assertEqual(len(t["paired"]),4)


if __name__=="__main__":
    unittest.main()
