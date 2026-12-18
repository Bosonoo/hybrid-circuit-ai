"""Word splits, causal character masking and conservative grading."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import release
import quill_world as w
import quill_test as exam
import recall_test
from lineage import PARENT,ancestor


class TestQuill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog,cls.transfer=w.catalog()

    def test_disjoint_visits(self):
        self.assertFalse(set(w.PRACTICE)&set(w.LONG+recall_test.NAMES))
        self.assertFalse(set(self.catalog)&set(self.transfer))
        self.assertNotIn(exam.tasks("long")[2],self.catalog)
        self.assertIn(exam.tasks("transfer")[2],self.transfer)
        for step in range(1,61):
            lessons=w.practice(step,self.catalog)
            self.assertEqual(len(lessons),4)
            self.assertEqual(len(set(v[1] for v in lessons)),4)
            self.assertTrue(all(len(t)==6+(step%2==0) for t in lessons))
            for lesson in lessons:
                self.assertFalse(any("dog" in q or "friend" in q or q==recall_test.PICTURE for q,_ in lesson))
                self.assertFalse(any(x in q for x in w.LONG for q,_ in lesson))
                self.assertEqual(lesson[-2][1].rsplit(" ",1)[-1],lesson[1+(step%2==0)][1].rsplit(" ",1)[-1])

    def test_alignment_and_causal_mask(self):
        dw=release.legacy().dw
        for i in (1,2,29,60):
            x,y,wgt=w.batch(i,self.catalog)
            self.assertTrue(torch.equal(x[:,1:],y[:,:-1]))
            self.assertTrue((y[:,-1]==0).all())
            self.assertTrue(torch.allclose(wgt.sum(1),torch.ones(4)))
            for ix,turns in enumerate(w.practice(i,self.catalog)):
                position=-1
                for j,(question,answer) in enumerate(turns):
                    b=position+len("Q: "+question+"\nA: ")
                    self.assertEqual(float(wgt[ix,max(0,position):b].sum()),0.)
                    position=b+len(answer)+1
                    seen=y[ix,b:position]
                    self.assertTrue(torch.equal(seen,torch.as_tensor(dw.encode(answer+"\n"))))
                    mass=float(wgt[ix,b:position].sum())
                    self.assertAlmostEqual(mass,(3 if j==len(turns)-2 else 1)/(len(turns)+2),places=6)
                self.assertEqual(position,x.shape[1])

    def test_improved_name_cannot_excuse_picture_loss(self):
        fixture={"parent":{"good":[True]*12},"fit":{"seed":2,"good":[True]*12}}
        rows={"parent":[dict(part="familiar",test="late",exact=6),dict(part="familiar",test="drawing",exact=14)],
              "fit":[dict(part="familiar",test="late",exact=14),dict(part="familiar",test="drawing",exact=0)]}
        self.assertFalse(exam.verdict(rows,fixture)["passed"])
        rows["fit"][1]["exact"]=14
        self.assertTrue(exam.verdict(rows,fixture)["passed"])
        fixture["fit"]["good"][5]=False
        self.assertFalse(exam.verdict(rows,fixture)["passed"])

    def test_distinct_roots(self):
        self.assertEqual(PARENT["dock"],"dial")
        self.assertEqual(PARENT["quill"],"dock")
        self.assertEqual(PARENT["seam"],"compare")
        self.assertEqual(PARENT["hinge"],"open")
        with self.assertRaises(AssertionError):
            ancestor(dict(stage="rehearse_quietink"),"dock")


if __name__=="__main__":
    unittest.main()
