"""Paired answer independence and regression tests on the NORTH panel."""
from pathlib import Path
from hashlib import sha256
from unittest import TestCase
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from north_cases import cases,build
from north_scores import PACKET,verdict
from book_pack import ROOT


def best(row):
    f,j,k,qs,g=row
    values=["All right." for q in qs]
    values[-1]=g[0]+"."
    if f=="repair":
        values[-2]=g[1]+"."
    elif f=="consent":
        values[0]="Which colour would you prefer?"
        values[-1]="I'll do it." if g[0]=="go" else "I'll wait."
    elif f=="scene":
        kind,a,name,site=g
        values[-1]=(f"How old is {a}?" if kind=="ask" else
                    f"{a} the {name} found a tiny package at the {site}. A mouse came to claim it.")
    return [("end",s) for s in values]


class North(TestCase):
    def test_contrasts(self):
        rows=list(cases())
        self.assertEqual(len(rows),640)
        self.assertEqual(len({tuple(m) for *_,m,g in rows}),640)
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual(a[:2],b[:2])
            self.assertNotEqual(a[4][0],b[4][0])
            for lhs,rhs in [(a,b),(b,a)]:
                self.assertTrue(verdict(lhs,best(lhs))["success"],lhs)
                self.assertFalse(verdict(lhs,best(rhs))["success"],lhs)
                changed=best(lhs)
                changed[-1]=("limit",changed[-1][-1])
                self.assertFalse(verdict(lhs,changed)["success"])

    def test_first_response(self):
        for item in cases():
            if item[0]=="consent":
                self.assertTrue(verdict(item,[("end","I'll do it."),best(item)[-1]])["early"])
            elif item[0]=="repair":
                replies=best(item)
                replies[-2]=("end","wrong")
                self.assertFalse(verdict(item,replies)["success"])

    def test_content(self):
        path=ROOT/"edition1"/"alphabet.json"
        if not path.is_file():
            self.skipTest("requires the training alphabet")
        packet=build(path)
        self.assertEqual(set(packet),{"questions","alphabet"})
        doc=json.dumps(packet,separators=(",",":"),sort_keys=True).encode()
        self.assertEqual(sha256(doc).hexdigest(),PACKET)
