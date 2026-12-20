import unittest
from collections import Counter
from stationeryr_cases import (lesson,media,exam,lock,words,LEARN,TERMS,SEEN,TERMS2)
from stationeryr_train import LOCK


class WritingOrder(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(lock(),LOCK)

    def test_match(self):
        for i in (1,2,3):
            changed=Counter()
            for a,b in zip(media(i),lesson(i),strict=True):
                self.assertEqual(a,dict(b,prompt=a["prompt"]))
                if a!=b:
                    changed[b["intent"]]+=1
            self.assertEqual(changed,{0:48,1:48})

    def test_side(self):
        xs=list(exam())
        for j in range(0,len(xs),3):
            a,b,c=xs[j:j+3]
            self.assertEqual(words(a["prompt"]),words(b["prompt"]))
            self.assertEqual([a["intent"],b["intent"],c["intent"]],[0,1,2])
            self.assertEqual(a["scene"],b["scene"])
            for x in (a,b):
                k=(x["group"]*17+5)%48
                p,q=TERMS2[k//12]
                u=x["prompt"].index(p)
                v=x["prompt"].index(q)
                self.assertEqual(int((u<v)==(x["intent"]==0)),x["first"])

    def test_holdout(self):
        self.assertFalse(set(LEARN)&set(SEEN))
        self.assertFalse(set(TERMS)&set(TERMS2))
        examples=list(exam())
        self.assertEqual(len(set(x["scene"] for x in examples)),48)
        self.assertEqual(len(set(x["prompt"].lower() for x in examples)),144)
