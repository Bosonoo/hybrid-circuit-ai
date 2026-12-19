"""Check that the localisation experiment isolates the contacts it names."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import json
import torch

if __package__:
    from . import junction_run as r,report
else:
    import junction_run as r,report


class JunctionTests(unittest.TestCase):
    @torch.no_grad()
    def test_clean_intervention_and_ordinary_transition(self):
        torch.set_num_threads(1)
        from parcel_route import Routed
        tests=r.deck(6)
        self.assertEqual(tests[0].shape,(6,20,14,10))
        for k in ("PD4","GP4"):
            rows=r.study(Routed(k),tests)
            self.assertEqual(len(rows),len(r.FORMS)*len(r.TESTS))
            self.assertEqual(len({j["outcome"] for j in rows if j["mode"]=="all"}),1)
            self.assertTrue(all(j["audit"]<.00001 for j in rows))

    def test_replayed_parent_needs_its_original_evidence(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(report,"DATA",Path(temp)),patch.object(report,"FILES",{}):
            initial=Path(temp)/"v2workspacefirst"
            restored=Path(temp)/"v2workspacesecond"/"replayed"
            for d in (initial,restored):
                d.mkdir(parents=True)
            name="mini1.json"
            src=dict(plan=dict(hash="a",config=dict(count=39)),progress=[dict(sha256="b",through=110)])
            for d in (initial,restored):
                (d/name).write_text(json.dumps(src))
            target=Path(restored.parent.name)/name
            with self.assertRaises(FileNotFoundError):
                report.read_parent(target)
            doc=dict(actual="b",origin="b",same=True,program=True,through=110)
            (restored/("audit"+name)).write_text(json.dumps(doc))
            self.assertEqual(report.read_parent(target),src)
            self.assertEqual(len(report.FILES),3)
            src["plan"]["config"]["count"]=40
            (restored/name).write_text(json.dumps(src))
            with self.assertRaises(AssertionError):
                report.read_parent(target)
