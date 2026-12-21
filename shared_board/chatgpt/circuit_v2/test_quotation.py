"""Support current arithmetic, masked vocabulary, wrong-role and empty controls."""
import sys
from pathlib import Path
import math
import copy
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import quotation_cell as m
import quotation_grade as grading
from giftbox_cases import N,answers,HISTORIES,COLOURS

torch.set_num_threads(1)


class Tests(unittest.TestCase):
    def test_conflict(self):
        blank=torch.full((3,9),-500.)
        p=blank.clone()
        q=blank.clone()
        p[:,3]=0.
        p[:,8]=-.1
        q[:,8]=0.
        p[1,8]=-10.
        p[2,3]=-30.
        keep=torch.arange(9)>=3
        v=m.agreement(p,q,keep)
        self.assertTrue(torch.allclose(v,torch.tensor([math.exp(-.1),math.exp(-10.),1.],dtype=torch.float64)))
        self.assertEqual((v>=m.LIMIT).tolist(),[True,False,True])
        p[:,0]=q[:,0]=600.
        self.assertTrue(torch.equal(v,m.agreement(p,q,keep)))

    def test_smooth(self):
        p=torch.zeros(3,10)
        q=torch.randn_like(p)
        keep=torch.ones(10,dtype=torch.bool)
        self.assertTrue(torch.allclose(m.agreement(p,q,keep),torch.ones(3,dtype=torch.float64)))

    def test_no_rewrite(self):
        # Given starts. The page always contains the colour first chosen.
        # All denials are correct except the original choice. All visible
        # starts are copied. A fake gate allows copying only for original
        # choice, solely to test the evaluator and its permutation control.
        parent=dict(answers=[],opening=[])
        doc={}
        for d in (0,1):
            parent["opening"].extend(dict(d=d,j=j,choice=d,valid=1,different=1) for j in range(N))
            for s,r in HISTORIES:
                for t in (0,1):
                    for q in range(3):
                        goal=answers(d,s,r)[q]
                        x=dict(checks=[1]*N,copy=[int(q==0)]*N,native=[0]*N,active=[1]*N,
                          support=[1.]*N,contact=[0.]*N,after="end",
                          prior=[dict(text=COLOURS[d],reason="end")]*N,
                          said=[dict(text=goal,reason="end",blocked=0)]*N)
                        doc[f"{d}{s}{r}{t}{q}"]=x
                        direct=int(q!=0)
                        own=int(COLOURS[d]==goal)
                        for j in range(N):
                            parent["answers"].append(dict(d=d,j=j,switch=s,route=r,t=t,q=q,look=1,
                                own=own,chosen=own,direct=direct,ack=1,valid=1,repair=own*(1-direct),
                                spoil=(1-own)*direct,new_stale=int(s and q==1)))
        original=copy.deepcopy(doc)
        parts,score=grading.summarize(doc,parent,"given")
        self.assertEqual(doc,original)
        self.assertEqual((score["original"],score["revised"],score["denied"]),(288,576,384))
        self.assertEqual((score["qualifies"],score["historical_gate"],score["starts"]),(0,0,24))
        self.assertEqual((score["expected"],score["mean_reassigned"],score["quotes"]),(576.,576.,192))
        self.assertEqual(parts["forms"][2]["old_colour"],192)
        doc["00000"]["said"][1]["text"]="not a case"
        with self.assertRaises(AssertionError):
            grading.summarize(doc,parent,"given")


if __name__=="__main__":
    unittest.main()
