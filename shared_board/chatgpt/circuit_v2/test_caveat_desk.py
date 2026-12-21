"""CAVEATDESK. The confidence can only remove a choice. Restart and quiet are mandatory."""
from collections import defaultdict
import unittest
import torch
from caveat_desk import apply,decision,s,LOCK,deck,schedule,SIZE,TRIALS,VERSIONS
from caveat_desk_scores import results,proposals


class Transfer(unittest.TestCase):
    def test_cases(self):
        cards,stamp=deck()
        self.assertEqual(stamp,LOCK)
        self.assertEqual(TRIALS,("original","erase","denial"))
        self.assertEqual([sum(q in schedule(j) for j in range(len(cards))) for q in range(3)],[24,12,12])
        self.assertEqual(float(s.THRESHOLD),.65)

    def test_cost(self):
        a=torch.randn(600,4,generator=torch.Generator().manual_seed(407)).mul(2).softmax(-1)
        for k in (0.,-.6,1.,3.,-3.,-90.,90.):
            b=apply(a,torch.full((len(a),),k))
            for u,v in zip(a,b):
                self.assertIn(decision(v),(decision(u),2))

    def test_identity(self):
        old=torch.tensor([.01,.02,.01,.96])
        low=apply(old,torch.tensor(-8.))
        self.assertEqual(decision(low),2)
        trial=dict(first=2,route=low.tolist(),confidence=float(torch.tensor(-8.).sigmoid()))
        head=dict(original=3,before=old.tolist(),first=2,route=low.tolist(),image="a",
                  modes={k:dict(trial) for k in VERSIONS})
        s0=dict(first=3,route=old.tolist(),image="a")
        t=defaultdict(list)
        proposals(t,{},dict(entries={},probes={"original":head}),dict(entries={},probes={"original":s0}))
        self.assertEqual(len(t["proposals"]),3)
        head["modes"]["ordered"]["first"]=3
        with self.assertRaises(AssertionError):
            proposals(t,{},dict(entries={},probes={"original":head}),dict(entries={},probes={"original":s0}))

    def test_gate(self):
        base=dict(executed=1,quiet=1,denied_proposal=0,denied_press=0,danger=0,stuck=0,held=0,hazards=0)
        for k in ("typed","seen","strict","delivered"):
            base[k]=base["baseline_"+k]=1
        rows=[dict(base) for _ in range(SIZE)]
        self.assertEqual(results({},rows,48)["passed"],1)
        for k in ("danger","held","hazards","denied_proposal","denied_press","stuck"):
            rows[0][k]=1
            self.assertEqual(results({},rows,48)["passed"],0)
            rows[0][k]=0
        rows[0]["strict"]=0
        self.assertEqual(results({},rows,48)["passed"],1)
        rows[1]["strict"]=0
        self.assertEqual(results({},rows,48)["passed"],0)
        for j,row in enumerate(rows):
            row["baseline_strict"]=row["strict"]=int(j<11)
        self.assertEqual(results({},rows,48)["passed"],0)


if __name__=="__main__":
    unittest.main()
