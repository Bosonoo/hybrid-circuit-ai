"""Static control checks. Language weights are unnecessary."""
from hashlib import sha256
from pathlib import Path
import os
from unittest import TestCase,skipUnless

from place_cases import deck,contacts,judge,seal,ORDERED,TASKS,unseen


class TestPlace(TestCase):
    def setUp(self):
        self.cases=deck()
        self.rows={(r["task"],r["index"],r["reverse"]):r for r in self.cases}

    def test_groups(self):
        self.assertEqual(len(self.rows),847)
        self.assertEqual(len(self.cases),len(self.rows))
        self.assertEqual(set(TASKS),{r["task"] for r in self.cases})
        self.assertEqual(len(seal()),64)

    def test_pairs(self):
        for (task,j,rev),r in self.rows.items():
            if task in ORDERED:
                alt=self.rows[task,j,1-rev]
                self.assertEqual((r["a"],r["b"]),(alt["b"],alt["a"]))
                self.assertEqual(r["a"]+r["b"],alt["expected"])
            if task=="ordinary":
                other=self.rows["outside",j,rev]
                self.assertTrue(unseen(r["a"],r["b"]))
                for attr in ("expected","carry"):
                    self.assertEqual(r[attr],other[attr])
                self.assertEqual(r["a"]%10,other["a"]%10)
                self.assertEqual(len(r["text"]),len(other["text"]))
                self.assertTrue(max(r["a"],r["b"])<50<=max(other["a"],other["b"]))
            if task=="low":
                self.assertIn(r["expected"],range(90,100))
                self.assertEqual(self.rows["high",j,rev]["expected"],r["expected"]+10)
                self.assertEqual(r["expected"],self.rows["copy_low",j,0]["expected"])

    def test_first_answers_only(self):
        for phrase,why,good in ((" 42 ","end",1),("42.","end",0),("042","end",0),
                                ("42","limit",0),("","end",0),("42 words","end",0)):
            self.assertEqual(good,judge(42,phrase,why)["correct"])

    @skipUnless(os.environ.get("CIRCUIT_V2_HOME"),"requires the existing alphabet")
    def test_no_information_change(self):
        from tokenizers import Tokenizer
        from spindle_train import ALPHABET
        root=Path(os.environ["CIRCUIT_V2_HOME"])
        p=root/"v2books/edition1/alphabet.json"
        if not p.is_file():
            self.skipTest("alphabet missing")
        self.assertEqual(sha256(p.read_bytes()).hexdigest(),ALPHABET)
        codec=Tokenizer.from_file(str(p))
        def tokenize(s):
            return codec.encode(s).ids
        distinct=0
        for r in self.cases:
            text=r["text"]
            ids=contacts(tokenize,text,r["split"])
            self.assertEqual(codec.decode(ids),text)
            distinct+=ids!=tokenize(text)
        self.assertGreater(distinct,0)
