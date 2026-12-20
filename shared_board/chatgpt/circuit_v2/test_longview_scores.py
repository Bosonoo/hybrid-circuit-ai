"""LONGVIEW thresholds, source union and counterfactual controls."""
from pathlib import Path
import unittest
import longview_scores as s


class Recount(unittest.TestCase):
    def test_locations(self):
        for v in s.ALL:
            for a in s.ARMS:
                for k in s.conditions(v):
                    src=s.source(v,a,3,k)
                    prefix="v2orchardplain" if v=="original" and k in s.STORIES else "v2longview"+v
                    self.assertEqual(src,Path(prefix+a+"3"))
        self.assertEqual(sum(len(s.conditions(x))*12*len(s.ARMS) for x in s.ALL),756)

    def test_coverage(self):
        z=dict(nwords=100,index=0,mark=1,through=1)
        seq={k:{"q":[]} for k in s.SOURCES}
        def score():
            return s.overlap(z,seq,"q","hinge","untouched")
        self.assertTrue(score()["clean_name"])
        seq["hinge"]["q"]=[[1,15]]
        seq["orchard"]["q"]=[[1,15]]
        self.assertEqual(score()["all8"],15)
        self.assertEqual(score()["strict"],1)
        seq["refrain"]["q"]=[[8,9]]
        self.assertEqual(score()["all8"],16)
        self.assertEqual(score()["strict"],0)
        z.update(nwords=1200)
        seq["hinge"]["q"]=[[1,32]]
        self.assertFalse(score()["clean_name"])
        seq["hinge"]["q"]=[[1,31]]
        self.assertTrue(score()["clean_name"])

    def test_screen(self):
        a=dict(receipt="same",reached_swap=5,donor_only=2,after900=4)
        self.assertEqual(s.side_effects(a,a,dict(after900=1),dict(donor_only=6))["transfer"],1)
        self.assertEqual(s.side_effects(a,a,dict(after900=2),dict(donor_only=6))["transfer"],0)
        self.assertEqual(s.side_effects(a,a,dict(after900=0),dict(donor_only=5))["transfer"],0)
        with self.assertRaises(AssertionError):
            s.side_effects(a,dict(receipt="different"),a,a)

    def test_benefit(self):
        prev=dict(untouched=dict(mark=2,mark_pairs=0,overuse=2),long=dict(through=2),xlong=dict(through=3))
        cand=dict(untouched=dict(mark=4,mark_pairs=1,overuse=2),long=dict(through=1),xlong=dict(through=2))
        self.assertEqual(s.advantage(cand,prev)["benefit"],1)
        for key,bad in (("mark",3),("mark_pairs",0),("overuse",3)):
            wrong=dict(cand,untouched=dict(cand["untouched"],**{key:bad}))
            self.assertFalse(s.advantage(wrong,prev)["benefit"])
        for k in ("long","xlong"):
            wrong=dict(cand,**{k:dict(through=0)})
            self.assertFalse(s.advantage(wrong,prev)["benefit"])
