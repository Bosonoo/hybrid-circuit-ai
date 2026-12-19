"""Numerical controls for the within-answer probe."""
from collections import Counter
import math
import unittest
import torch
import book_cell
import book_reply
from breath_cases import messages,cut,STAGES
from breath_run import measures,sample


class TapTests(unittest.TestCase):
    def test_pair(self):
        a,b,c,d,_,_=messages("El","key",0)
        self.assertEqual(a.replace("long","short"),b)
        self.assertEqual(Counter(c.split()),Counter(d.split()))
        self.assertNotEqual(c,d)
        text=("The sun went down. It was cold. "*190).strip()
        cuts=cut(text)
        self.assertEqual(tuple(x[0] for x in cuts),STAGES)
        for n,words,u,v in cuts:
            self.assertTrue(n<=words<=n+90 and text[u:v]==".")
            self.assertEqual(words,len(text[:v].split()))
        self.assertIsNone(cut("Too short."))

    def test_odds(self):
        z=torch.zeros(7,4096,dtype=torch.double)
        z[1,3]=math.log(2)
        z[3,0]=math.log(2)
        r=measures(z)
        self.assertAlmostEqual(r[0]["delta"],math.log(2))
        self.assertAlmostEqual(r[0]["long"],1/4096)
        self.assertLess(r[1]["delta"],0)
        self.assertEqual(r[2]["tv"],0)
        z[6,7]=1
        with self.assertRaises(AssertionError):
            measures(z)

    @torch.no_grad()
    def test_serial(self):
        torch.manual_seed(7312)
        obj=object.__new__(book_reply.Reader)
        obj.device="cpu"
        obj.tokens=lambda text:[ord(c)+8 for c in text]
        taps=[(20,20,"word",1),(20,20,"stop",3)]
        packet=("","",["a","cd","de","ef","fg","gh"],[73,41,79,94],taps)
        for kind in ("rail","rivet","cadenza"):
            obj.net=book_cell.make(kind,fast=False).eval()
            a=sample(obj,packet,0,1)
            b=sample(obj,packet,0,4)
            self.assertEqual(len(a),9)
            for x,y in zip(a,b,strict=True):
                self.assertAlmostEqual(x["delta"],y["delta"],delta=.0001)
                self.assertAlmostEqual(x["tv"],y["tv"],delta=.0001)
            j=[obj.prompt([("user",x)])+packet[3] for x in packet[2]]
            logit,_=obj.advance(j+[j[0]])
            self.assertAlmostEqual(measures(logit)[0]["delta"],a[6]["delta"],delta=.0001)
