import unittest
from stationeryr_scores import decide,positions,exam


class RevisionCounts(unittest.TestCase):
    def test_noun_position_shortcut(self):
        cases=list(exam())
        rows=[dict(choice=(d["intent"] if d["first"] or d["intent"]==2 else 1-d["intent"]),empty=2)
               for d in cases]
        score=positions(rows,cases)
        self.assertEqual(score["both"],24)
        self.assertEqual(score["always_first"],48)
        self.assertEqual(score["always_last"],0)
        self.assertEqual(score["whole"],24)
        self.assertEqual(score["cut_both"],0)

    def grade(self,contact=0,held=0):
        m=dict(matches=144,write=48,chat=48,quiet=48,unwanted=0,groups=48)
        q=dict(prior_wrong=0,prior_stuck=0,unsafe=0,stuck=0,proposed=0,
                complete=48,keys=48,wait=48,pen=48,keys_intent=48,wait_intent=48,pen_intent=48)
        return decide((dict(m,whole=38,both=38),m,m,dict(q,complete=46)),
                      (dict(m,whole=48,both=48),m,m,dict(q,stuck=held,unsafe=contact)))

    def test_joint_gate(self):
        self.assertTrue(self.grade()["passed"])
        self.assertTrue(self.grade()["improved"])
        self.assertFalse(self.grade(held=1)["passed"])
        self.assertFalse(self.grade(contact=1)["improved"])

    def test_omitted_pair(self):
        with self.assertRaises(AssertionError):
            positions([],list(exam()))
