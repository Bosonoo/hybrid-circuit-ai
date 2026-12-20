"""Gate checks and exact source inclusion boundaries with synthetic counts."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from freshink_scores import classify,comparison,selective,EXAMS
from freshink_run import plan
from spindle_run import noises
from hashlib import sha256


class FreshComparison(unittest.TestCase):
    def test_conditions(self):
        settings=[plan("onceballadlarge",3,x,dict()) for x in ("select","even")]
        self.assertEqual(settings[0]["raw"],sha256(noises(3).numpy().tobytes()).hexdigest())
        self.assertEqual([k for k in settings[0] if settings[0][k]!=settings[1][k]],["phase"])

    def test_boundaries(self):
        row=dict(mode="long",nwords=1000,through=1)
        hit=dict(longest=31,union8=150,within=1)
        self.assertEqual(classify(row,hit)["strict"],1)
        self.assertEqual(classify(row,dict(hit,union8=151))["strict"],0)
        self.assertEqual(classify(row,dict(hit,longest=32))["strict"],0)
        self.assertEqual(classify(row,dict(hit,longest=32))["screen"],1)
        self.assertEqual(classify(dict(row,nwords=0),dict(hit,union8=0))["strict"],0)
        self.assertEqual(classify(dict(row,through=0),hit)["screen"],0)

    def test_no_shortcuts(self):
        control={k:dict(passed=120,through=9,screen=0,screen_pairs=0,strict=0,strict_pairs=0,
                      at1200=5,end1200=5,get_job=0,nwords=6100,spindle_pct=80.) for k in EXAMS}
        fit=dict(control,long=dict(control["long"],through=5,screen=3,screen_pairs=1,spindle_pct=40.))
        a=comparison(1,"barebriefbase","select",fit,control,dict(retained=False))
        b=comparison(1,"barebriefbase","even",control,control,dict(retained=True))
        self.assertTrue(a["overlap_gain"])
        self.assertFalse(a["numeric_only"] or a["gain_long_kept"])
        self.assertTrue(selective(a,b)["benefit"])
        self.assertFalse(selective(a,b)["both"])
        cut=dict(fit,long=dict(fit["long"],at1200=4))
        self.assertFalse(comparison(1,"barebriefbase","select",cut,control,dict(retained=True))["overlap_gain"])


if __name__=="__main__":
    unittest.main()
