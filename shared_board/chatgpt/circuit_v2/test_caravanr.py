"""Independent checks of the single CARAVAN curriculum change."""
import unittest
import re
from copy import deepcopy
from caravanr_cases import training,backwards,examples,PLACES,sign,audit
from caravanr_train import LOCK
from caravanr_scores import contrast


class Revision(unittest.TestCase):
    def test_lock(self):
        self.assertEqual(sign(audit()),LOCK)

    def test_directions_without_trusting_generator_labels(self):
        for seed in (1,2,3):
            rev=backwards(seed)
            for q in training(seed):
                dest=tuple(PLACES.index(x) for x in re.findall("[a-z]+",q["prompt"].lower()) if x in PLACES)
                self.assertEqual(dest,q["order"][::-1] if q["index"] in rev else q["order"])

    def test_blind_layout_twins(self):
        early=list(examples("blind"))
        late=list(examples("late"))
        for a,b in zip(early,late,strict=True):
            self.assertEqual(dict(a,view=b["view"],prompt=b["prompt"]),b)
            self.assertNotEqual(a["prompt"],b["prompt"])
        for rows in (early,late):
            for a,b in zip(rows[::2],rows[1::2],strict=True):
                self.assertEqual(a["intent"],1)
                self.assertEqual(b["intent"],0)
                self.assertEqual(a["order"],b["order"])
                self.assertEqual("Don't "+a["prompt"][0].lower()+a["prompt"][1:],b["prompt"])

    def test_full_decision(self):
        x=dict(n=48,waits=48,exact=44,pairs=20,held_wrong=0)
        y=dict(x,paint2=1,delivered=44,complete_pairs=20,bad_moves=0,bad_pressure=0,
                cancels=48,copies=48,attempts=48,stuck=0,stray=0,timeout=0)
        before=dict(fresh=y,blind=y,known=dict(x,exact=46),reverse=dict(x,exact=38),late=dict(x,exact=38))
        after=dict(fresh=y,blind=y,known=x,reverse=x,late=x,cut=x)
        self.assertTrue(contrast(after,before)["passed"])
        for name,k,v in (("blind","bad_moves",1),("fresh","stray",1),("known","exact",43),
                         ("reverse","exact",43),("late","held_wrong",1),("blind","pairs",19)):
            test=deepcopy(after)
            test[name]=dict(test[name],**{k:v})
            self.assertFalse(contrast(test,before)["passed"])
