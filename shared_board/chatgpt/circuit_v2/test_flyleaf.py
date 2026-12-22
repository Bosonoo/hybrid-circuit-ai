"""FLYLEAF. Fixtures for the active trace, masking, selection and grading."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleaf_cell as cell
import flyleaf_measure as exam


class Tests(unittest.TestCase):
    def test_age(self):
        rails=cell.rc.alphabet()
        a=cell.charged(1)[0]
        b=cell.update(rails,a,"...   ")
        self.assertTrue(np.array_equal(a,b))
        c=cell.update(rails,a,"Mike")
        self.assertEqual(c[-1],.25)
        d=cell.update(rails,c,"ok ok")
        self.assertTrue(np.array_equal(cell.update(rails,a,"Mike. OK, OK"),d))
        self.assertEqual(d[-1],.25**3)
        self.assertTrue(np.array_equal(c[:-1],cell.signature(rails,["MIKE, who?"])[0]))
        self.assertEqual(a[-1],1.)

    def test_no_letter_source(self):
        rails=cell.rc.alphabet()
        z=cell.signature(rails,["...","- OK!","zz", "                n"])
        r=cell.alignment(np.stack([cell.update(rails,cell.charged(1)[0],"ok")[:-1]]*4),z)
        self.assertEqual(r[0],0.)
        self.assertEqual(r[1],1.)
        self.assertLess(abs(r[2]),.9)
        self.assertEqual(r[3],0.)

    def test_precommit(self):
        from unittest.mock import patch
        class Dummy:
            def admit(self,s,take,open_page):
                return [open_page(j) if allow else "skip" for j,allow in enumerate(take)]
        import torch
        rails=cell.rc.alphabet()
        x=torch.ones(2,7,dtype=torch.float64)
        before=cell.charged(2)
        trace=cell.remember(rails,before,[[1],[2]],lambda ids:"Mimi" if ids==[1] else "John")
        q=trace.copy()
        w=np.zeros(16)
        w[7]=-1.
        w[-1]=.5
        calls=[]
        def see(j):
            calls.append(j)
            return "seen"
        with patch.object(cell,"preview",return_value=([dict(text="Mimi")]*2,[3,3])):
            selected,levels,*_=cell.choose(Dummy(),None,x,rails,trace,w,see)
        self.assertEqual(calls,[1])
        self.assertEqual(selected,["skip","seen"])
        self.assertLess(levels[0],0.)
        self.assertTrue(np.array_equal(q,trace))

    def test_pair(self):
        common=dict(mode="early",panel="begin",event="natural",j=1,distinct=1,ack=1,correct=1,harm=0)
        rows=[dict(**common,look=1,direct=0,strict=1,draw=0),
              dict(**common,look=0,direct=1,strict=0,draw=1)]
        q=exam.pairs(rows)[0]
        self.assertEqual((q["strict"],q["toward"],q["away"]),(1,1,0))
        rows[1]["look"]=1
        self.assertEqual(exam.pairs(rows)[0]["strict"],0)
        rows[1]["ack"]=0
        self.assertEqual(exam.pairs(rows)[0]["eligible"],0)

    def test_rate(self):
        rows=[]
        for j in range(4):
            rows.append(exam.outcome(dict(panel="begin",event="natural",draw=0,j=j,direct=0,
              helpful=int(j==0),costly=0,valid=1,ack=1,distinct=0,own=int(j==0),evidence=0,
              own_stale=0,direct_stale=0,own_imagined=0,direct_imagined=0),"live",float(j==0)))
        total=exam.total(rows)
        self.assertEqual(total["equal_rate10"],1.5)
        self.assertEqual(total["utility10"],9)


if __name__=="__main__":
    unittest.main()
