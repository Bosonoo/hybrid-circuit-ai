"""Receipt invariants and a counterfactual with two identical acknowledgements."""
import unittest
from parlance_cases import contexts,standard,lock,instruction,group,classify,request,SETS
from parlance_run import LOCK


def reply(s):
    return dict(text=s,reason="end")


class WordTest(unittest.TestCase):
    def test_binding(self):
        self.assertEqual(lock(),LOCK)
        for mode in SETS:
            for d in contexts(mode):
                self.assertEqual(instruction(d,standard(mode),"sham"),d["sham"])
                self.assertEqual(instruction(d,standard(mode),"change"),d["change"])
                self.assertIn("reject",instruction(d,"swap","sham"))
                self.assertIn("accept",instruction(d,"swap","change"))
        self.assertEqual(request("choice").replace("name","label"),request("label"))

    def test_branches(self):
        d=contexts("xshort")[0]
        def answer(k):
            return dict(ack=reply("OK"),object=reply(d[k]),name=reply(d["name"]))
        p=classify(d,answer("alt"),answer("obj"))
        self.assertEqual((p["whole"],p["names"],p["lure"]),(1,2,0))
        v=classify(d,answer("name"),answer("name"))
        self.assertEqual((v["whole"],v["ack"],v["names"],v["lure"]),(0,2,2,2))
        self.assertEqual(classify(d,answer("obj"),answer("alt"))["reversed"],1)
        sample=reply(d["obj"])
        self.assertEqual(group(sample,d),"obj")
        sample["reason"]="limit"
        self.assertEqual(group(sample,d),"cap")
