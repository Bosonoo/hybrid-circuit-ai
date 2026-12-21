"""IMPRINT controls for position alignment and reporting."""
import unittest
from copy import deepcopy

import torch

from underprint_run import distance
from underprint_cases import (BACKGROUNDS,REPLIES,WHICH,CONDITIONS,BRANCHES,
                             ELSE,summary,INTERVALS,LIMIT,SPLIT)


def token(name):
    return dict(ids=[ord(x) for x in name],reason="end",text=name)


def sample():
    records={}
    for k in BACKGROUNDS:
        records[k]={q:token("A" if k=="exact" else "B") for q in REPLIES}
    return records,{key:deepcopy(records[k]) for key,(k,_) in zip(BRANCHES,CONDITIONS,strict=True)}


class Underprint(unittest.TestCase):
    def test_site(self):
        self.assertEqual(INTERVALS[-1]+SPLIT+2,LIMIT)
        self.assertEqual(INTERVALS[-1],3948)
        s=torch.arange(4).repeat(3).float().reshape(12,1)
        u=torch.zeros((12,2,5))
        u[-1,1,-1]=.25
        rows=distance(((s,), (u,s)),"late")
        self.assertEqual([r["maximum"] for r in rows],[0.]*11+[.25])

    def test_no_shift(self):
        a,b=sample()
        _,d=summary(a,b)
        self.assertEqual(d["changes"],0)
        self.assertEqual(d["passes"],0)
        b[BRANCHES[0]][WHICH[0]]=token("C")
        with self.assertRaises(AssertionError):
            summary(a,b)

    def test_correct_only_with_controls(self):
        a,b=sample()
        for j,(k,r) in enumerate(CONDITIONS):
            if r=="unchanged" or k=="exact":
                continue
            for q in WHICH:
                b[BRANCHES[j]][q]=token("Fred" if r=="f" else "Beth")
        _,d=summary(a,b)
        self.assertEqual((d["first"],d["second"],d["changes"],d["passes"]),(3,3,12,1))
        b[BRANCHES[-1]][ELSE[0]]=token("bad")
        self.assertEqual(summary(a,b)[1]["passes"],0)


if __name__=="__main__":
    unittest.main()
