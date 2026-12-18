"""Keep measured, failed and inherited results apart."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))

import by_checkpoint as compare
import lineage


class Attribution(unittest.TestCase):
    def setUp(self):
        self.tables={key:[] for key in compare.ROWS}
        self.live=dict(checkpoint="v2contacttime2/u000400.pt",test="live",gap="1",
                       moves="0",raw="0",correct="11",same="12",n="12",seed="2",run="test")
        self.word=dict(checkpoint="v2distinguish2/u001000.pt",split="check",arm="late_wrong",
                       face="2",drift="0",safe="True",visits="8",n="8",run="example",seed="2")

    def test_no_inherited_results(self):
        self.tables["retention"]=[self.live]
        self.tables["readback_panels"]=[self.word,dict(self.word,split="dev")]
        data,rows=compare.cells(self.tables)
        self.assertNotIn("original",data["distinguish",2])
        self.assertNotIn("new_reply",data["contacttime",2])
        self.assertEqual("11/12",data["contacttime",2]["original"])
        self.assertEqual("12/12",data["contacttime",2]["unchanged"])
        self.assertEqual(3,len(rows))
        self.assertIn("| DISTINGUISH | 2 | — | — | — | 8/8 |",compare.document(data))

    def test_flags_not_lost(self):
        self.tables["readback_panels"]=[dict(self.word,drift="1")]
        data,rows=compare.cells(self.tables)
        self.assertTrue(rows[0]["flag"])
        self.assertEqual("8/8*",data["distinguish",2]["new_reply"])
        self.assertIn(r"8/8\*",compare.document(data))

    def test_reject_seed_mismatch_and_duplicates(self):
        for rows in ([dict(self.live,seed="1")],[self.live,self.live],
                     [self.live,dict(self.live,checkpoint="v2contacttime2/u000412.pt")]):
            self.tables["retention"]=rows
            with self.assertRaises(AssertionError):
                compare.cells(self.tables)

    def test_delay_is_not_a_new_answer_test(self):
        self.tables["retention"]=[dict(self.live,test="reach",ticks="10000",moves="32",drift="0",
                                       same="4",n="4")]
        data,rows=compare.cells(self.tables)
        self.assertEqual("4/4",data["contacttime",2]["reach"])
        self.assertNotIn("original",data["contacttime",2])
        self.assertFalse(rows[0]["flag"])

    def test_parent_manifest(self):
        child=dict(stage="rehearse_distinguish",seed=2,source="example",checkpoint_parent="p")
        source=dict(stage="rehearse_width",seed=2,sha256="example")
        with patch.object(lineage,"parent_check",return_value=source) as mock:
            self.assertEqual(source,lineage.ancestor(child,"width"))
            mock.assert_called_once_with("p","width.json")
        for change in (dict(stage="rehearse_backoff"),dict(seed=1),dict(sha256="wrong")):
            with patch.object(lineage,"parent_check",return_value=dict(source,**change)):
                with self.assertRaises(AssertionError):
                    lineage.ancestor(child,"width")

    def test_ancestor_rejects_ablated_timing(self):
        child=dict(stage="rehearse_reflect",seed=1,source="a",checkpoint_parent="p")
        parent=dict(stage="rehearse_contacttime",seed=1,sha256="a",remove="motion")
        with patch.object(lineage,"parent_check",return_value=parent):
            with self.assertRaises(AssertionError):
                lineage.ancestor(child,"scriber")


if __name__=="__main__":
    unittest.main()
