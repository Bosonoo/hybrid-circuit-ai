"""CLOSINGS. Counterexamples for interpreting a later answer as a late reference."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from closings import ANSWERS,mark,identity,combine,read,ROOT,encode,material


def fixture(n=1200):
    return dict(nwords=n,after900=int(n>900),object_late=int(n>900),varied=1,
                first100=1,other=0,overuse=0,all_answers=1,needed=0,through=0,
                mark=int(n>=1200),reached_swap=1,stopped_reply=1,
                **{"get_"+k:1 for k in ANSWERS})


class Endings(unittest.TestCase):
    def test_answer_after_short_draft(self):
        t=mark(fixture(900))
        self.assertEqual((t["no_person_short"],t["use_recall"],t["joint"]),(1,0,0))
        self.assertEqual(mark(fixture(901))["use_recall"],1)

    def test_alternative_was_only_discussed(self):
        t=fixture()
        t.update(get_sham_prop=0,all_answers=0)
        a=mark(t)
        self.assertEqual((a["late"],a["person_both"],a["object_lost"],a["use_recall"]),(1,1,1,0))
        self.assertTrue(a["mention_no_recall"])

    def test_mention_and_story_are_distinct(self):
        d=fixture()
        self.assertEqual(mark(d)["joint"],0)
        d.update(needed=1,through=1)
        self.assertEqual(mark(d)["joint"],1)
        d.update(object_late=0)
        self.assertEqual(mark(d)["no_object_long"],1)
        self.assertEqual(mark(d)["joint"],0)

    def test_no_baseline_intervention(self):
        with self.assertRaises(ValueError):
            identity(dict(arm="barebriefbase",seed="3",view="original",mode="swap"))
        with self.assertRaises(ValueError):
            mark(dict(fixture(900),after900=1))

    def test_reject_partial_or_duplicate(self):
        rows=read(ROOT,"longview_named")
        totals=read(ROOT,"longview_names")
        for bad in (rows[1:],rows+[rows[0]],rows[:-1]+[dict(rows[-1],nwords="99"+rows[-1]["nwords"])]):
            with self.assertRaises(AssertionError):
                combine(bad,totals)

    def test_public_recount(self):
        self.assertEqual(encode(material()),(ROOT/"metrics"/"closings.csv").read_bytes().replace(b"\r\n",b"\n"))


if __name__=="__main__":
    unittest.main()
