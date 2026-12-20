"""Controlled overlap examples without the language weights or stored passages."""
from unittest import TestCase
import numpy as np

from pressrun import lp,check_against
from pressrun_scores import per_draft,criteria


class Check(TestCase):
    labels=[("spindle","craft"),("spindle","archive"),("spindle","archive"),("refrain","long")]

    def scan(self,words,sources):
        return np.asarray([lp.spans({"q":words},turns)[0]["q"] for turns in sources],int)

    def test_duplicate_streams_and_exclusive_positions(self):
        x=list(range(23))
        matrix=self.scan(x,[[x[:17]],[x[6:14]],[x[6:14]],[x[15:23]]])
        a,d=per_draft(matrix,self.labels)
        self.assertEqual((23,17,7,16),(a["covered"],a["craft"],a["lost"],a["without"]))
        self.assertEqual(8,d["spindle","archive"]["matched"])
        self.assertEqual(0,d["spindle","archive"]["unique_to_group"])
        self.assertEqual(17,a["longest"])
        self.assertEqual(1,criteria("bareballadlarge","long",[a]*12)["long_rule"])

    def test_no_cross_turn_matches(self):
        v=list(range(14))
        a,_=per_draft(self.scan(v,[[v[:7],v[7:]],[],[],[]]),self.labels)
        self.assertEqual(0,a["covered"])
        self.assertEqual("none",a["strongest"])

    def test_empty(self):
        a,_=per_draft(np.zeros((4,0),int),self.labels)
        self.assertEqual(0,a["words"])
        self.assertEqual(0,criteria("bareballadlarge","long",[a]*12)["long_rule"])
        self.assertEqual(0,criteria("bareballadlarge","short",[a]*12)["short_rule"])

    def test_exact_edges(self):
        x=list(range(20))
        a,_=per_draft(self.scan(x,[[x[:10]],[x[6:14]],[],[]]),self.labels)
        out=criteria("onceballadlarge","long",[a]*12)
        self.assertTrue(out["cost30"])
        self.assertFalse(out["most"])
        self.assertEqual(0,out["long_rule"])

    def test_reject_span_across_outputs(self):
        a=np.zeros((16,16),int)
        a[2,3]=8
        with self.assertRaises(AssertionError):
            list(check_against(a,list(range(16)),{"a":[0]*8,"b":[0]*8}))
