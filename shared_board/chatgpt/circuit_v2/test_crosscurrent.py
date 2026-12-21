import unittest
import torch
import crosscurrent_run as c


class ClashTests(unittest.TestCase):
    def test_sources(self):
        x=torch.tensor([1.,-1.,1.,-1.])
        quiet=torch.zeros_like(x)
        self.assertEqual(c.oppose(x,-x),1.)
        self.assertEqual(c.oppose(quiet,quiet),0.)
        self.assertEqual(c.oppose(x,x),0.)
        self.assertEqual(c.oppose(x,x.roll(1)),1.)
        self.assertTrue(torch.equal(quiet+quiet,x+(-x)))
        self.assertAlmostEqual(c.oppose(5*x,-5*x),1.)
        self.assertAlmostEqual(c.align(x,x),1.)
        self.assertAlmostEqual(c.align(x,-x),-1.)

    def test_controls(self):
        tests,stamp=c.s.cases()
        rows,digest=c.create(tests)
        self.assertEqual(digest,c.LOCK)
        for p,t in rows.items():
            for item in t:
                a=item["notice"]
                self.assertEqual(len(item["origin"]),len(item["new"]))
                self.assertEqual(a["revision"].replace("first","other"),a["side"])
                self.assertNotEqual(a["revision"],a["confirm"])
                self.assertNotIn(item["origin"],item["check"])
                self.assertNotIn(item["new"],item["check"])

    def test_record(self):
        h=torch.randn(9,128)
        before=h.clone()
        trace=c.packet(h)
        self.assertTrue(torch.equal(before,h))
        self.assertEqual(len(trace),9)
        self.assertEqual(sum(x["first"]+x["last"] for x in trace),2)
        for z in trace:
            self.assertAlmostEqual(z["positive"]-z["negative"],z["signed"],places=6)
