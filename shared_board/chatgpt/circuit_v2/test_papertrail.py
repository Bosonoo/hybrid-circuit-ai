import unittest
import torch
from papertrail_scores import compare,decision,one
from relevance_cell import transfer
from collections import namedtuple


def mark(source):
    return dict(direct_visit=int(not source),looked=int(source),start=3 if source else 1,
        eligible=1,correct=1,provisional=1,proposal=1,direct=int(not source),
        offered=int(source),source=1 if source else 3,confidence=3 if source else 1,
        stale=0,offered_old=1)


class PaperTests(unittest.TestCase):
    def test_settings_round_trip(self):
        from unittest.mock import patch
        from pathlib import Path
        import json
        import papertrail_run as exam
        with patch.object(exam,"digest",return_value="h"):
            cfg=exam.settings(Path("."),"model",1)
        self.assertEqual(json.loads(json.dumps(cfg)),cfg)

    def test_identical_visible_question(self):
        r=compare(mark(True),mark(False))
        self.assertEqual([r[k] for k in ("delivered","unique","strict","source","readiness","file","direct")],
                         [1,1,1,1,0,0,0])
        self.assertTrue(decision(dict({k:24*x for k,x in r.items()},
                                     early=0,edits=0,stuck=0))["passed"])

    def test_pressure_and_stale(self):
        a,b=mark(True),mark(True)
        b.update(stale=1,correct=0,offered=0)
        r=compare(a,b)
        self.assertEqual((r["stale"],r["would_be_stale"],r["strict"]),(1,1,0))
        r=compare(mark(True),mark(False))
        self.assertFalse(decision(dict({k:24*x for k,x in r.items()},
                                      early=1,edits=0,stuck=0))["passed"])

    def test_missing(self):
        z=one("revision",dict(origin="a",fresh="b"),{},{},0)
        self.assertEqual((z["start"],z["eligible"],z["correct"],z["offered"]),(-1,0,0,0))

    def test_source_does_not_transfer_body(self):
        Page=namedtuple("Page","language hand")
        a,b=[(Page(((torch.tensor([n]),),(torch.full((1,24),n),)),2*n),(n,1)) for n in (3,7)]
        y=transfer(a,b)
        self.assertTrue(torch.equal(y[0].language[-1][0],b[0].language[-1][0]))
        self.assertEqual((y[0].hand,y[1]),(6,(3,1)))
        self.assertEqual(int(y[0].language[0][0][0]),3)
        y[0].language[-1][0].fill_(2)
        self.assertTrue(b[0].language[-1][0].eq(7).all())


if __name__=="__main__":
    unittest.main()
