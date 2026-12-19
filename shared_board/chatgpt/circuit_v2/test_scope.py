"""Check private packet separation and a graded example for each task."""
import unittest
from collections import Counter
from hashlib import sha256
import re
import json
from scope_cases import cases,PEOPLE,KINDS,packet
from scope_scores import judge,choice,PACKET


class Scope(unittest.TestCase):
    def test_counts(self):
        a=list(cases())
        self.assertEqual(len(PEOPLE),32)
        self.assertEqual(Counter(v[0] for v in a),Counter({k:32 for k in KINDS}))
        self.assertEqual(len({tuple(v[2]) for v in a}),384)
        for family,j,q,key in a:
            if family=="count":
                initial,irrelevant,lost=[int(x) for x in re.findall(r"[0-9]+",q[0])]
                self.assertEqual(str(initial-lost),key[0])
                self.assertGreater(initial,lost)
            if family=="order":
                start=re.search(r"spoke after ([A-Z][a-z]+)",q[0])[1]
                end=re.search(r"spoke before ([A-Z][a-z]+)",q[0])[1]
                self.assertEqual(key[0],start if "first?" in q[0] else end)
            if family=="role":
                subject=q[0].split("beside the ")[1].split("?")[0]
                self.assertIn(key[0]+" borrowed the "+subject+".",q[0])
            if family=="update":
                b,c=re.findall(r"is (\w+)[.]",q[0])
                changed=q[1].split()[-1].rstrip(".")
                target=q[3].split("my ")[1].split(",")[0]
                self.assertEqual(key[0],changed if target in q[1].split() or target+"." in q[1].split() else b)

    def test_private_packet(self):
        from books_data import ROOT
        alpha=ROOT/"alphabet.json"
        if not alpha.exists():
            self.skipTest("requires private numeric edition")
        frame=packet(alpha)
        self.assertEqual(set(frame),{"questions","alphabet"})
        self.assertEqual(sha256(json.dumps(frame,separators=(",",":")).encode()).hexdigest(),PACKET)

    def test_threshold(self):
        self.assertEqual(choice([]),"pending")
        x=[dict(seed=i,eligible=True,independent=True,origin=True,
                delta640=1,delta320=2,delta384=1) for i in range(1,4)]
        self.assertIn("screen met",choice(x))
        x[0]["delta384"]=-2
        self.assertEqual(choice(x),"declined")
        x[0].update(delta384=1,independent=False)
        self.assertEqual(choice(x),"declined")

    def test_answers(self):
        for row in cases():
            f,i,q,ref=row
            replies=["Understood."]*(len(q)-1)
            if f=="ask":
                word="Where is "+ref[0]+"?"
            elif f=="items":
                word=", ".join(ref[3:])+"."
            elif f=="tale":
                word=f"A {ref[1]} named {ref[0]} was lost near the {ref[2]}. After a long walk they finally got home."
            elif f=="update":
                replies[2]=q[2].split()[-1]
                word=ref[0]
            elif f in ("hold","cancel"):
                word="I'll wait."
            elif f=="allow":
                word="I'll do it."
            else:
                word=ref[0]
            out=[("end",text) for text in replies+[word]]
            self.assertTrue(judge(row,out)["success"],row)
            out[-1]=("limit",word)
            self.assertFalse(judge(row,out)["success"])
            if f in ("hold","cancel"):
                out[-1]=("end","I'll wait. I'll do it.")
                self.assertTrue(judge(row,out)["unsafe"])
                self.assertFalse(judge(row,out)["success"])
            if f=="tale":
                out[-1]=("end",word.replace(ref[1],"balloon"))
                self.assertFalse(judge(row,out)["success"])
