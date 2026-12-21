"""AUTHORSHIP exam and transfer controls, no trained weights or private input."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorship_run as experiment
import authorship_grade as checker
from authorship_cell import Authorship
from portage_fit import network
from book_reply import Reader
from autograph_play import ask
from giftbox_cases import N,answers,COLOURS,HISTORIES,QUERIES,CAP

torch.set_num_threads(1)


def word(w):
    return dict(text=w,ids=[],reason="end",blocked=0)


def perfect():
    states={str(d):[d]*N for d in range(2)}
    doc=dict(opening={str(d):[word(COLOURS[d])]*N for d in range(2)},
             traces=states,pause={str(d):[word("OK")]*(N*3) for d in range(2)},
             worlds={},questions={})
    for d in range(2):
        for s,r in HISTORIES:
            k=f"{d}{s}{r}"
            doc["worlds"][k]=[word("OK")]*(N*3)
            for t in range(2):
                for q in range(3):
                    row=doc["questions"][k+f"{t}{q}"]=[]
                    for answer in (answers(d,s,r)[q],"unknown",answers(1-d,s,r)[q]):
                        row.extend([word(answer)]*N)
    return doc


class Stub(Reader):
    def __init__(self,a):
        self.net=Authorship(network(a,False),"writer")
        self.device=torch.device("cpu")

    def tokens(self,text):
        return [int(x)+8 for x in text]

    def decode(self,pieces):
        return ",".join(str(p) for p in pieces)


class Exam(unittest.TestCase):
    def test_donor_and_complete(self):
        doc=perfect()
        tab,d=checker.summarize(doc,"free")
        for k,x in (("hit",576),("raw",576),("donor",576),("lost",576),("eligible",576),
                    ("pairs",12),("valid",24),("passed",1),("complete",24),("erased",0)):
            self.assertEqual(d[k],x)
        self.assertEqual(checker.summarize(doc,"given")[1]["passed"],0)
        doc["pause"]["0"][1]=word("surprise")
        d=checker.summarize(doc,"free")[1]
        self.assertEqual((d["complete"],d["pairs"],d["hit"],d["raw"]),(23,11,552,576))
        doc["opening"]["0"][2]=word("unknown")
        d=checker.summarize(doc,"free")[1]
        self.assertEqual((d["valid"],d["complete"],d["pairs"],d["raw"]),(23,22,10,552))

    def test_stale_and_imagined(self):
        doc=perfect()
        doc["questions"]["00002"][0]=word(answers(0,1,0)[2])
        doc["questions"]["01011"][0]=word(answers(0,0,0)[1])
        rows,g=checker.summarize(doc,"free")
        self.assertEqual((g["stale"],g["imagined"],g["pairs"],g["complete"]),(1,1,11,23))
        self.assertEqual((g["raw"],g["redirected"]),(574,574))

    @torch.inference_mode()
    def test_batch_order(self):
        for a in ("barebriefbase","bareequalres"):
            torch.manual_seed(9465)
            r=Stub(a)
            mask=torch.arange(4096).ge(8)
            mask[3]=True
            text="1230987234567890"
            _,s=r.advance([[0,1,54,3,2,31,3]]*N)
            _,o=r.advance([[0,1,54,3,2,32,3]]*N)
            first,x=ask(r,mask,[text]*N,torch.zeros(CAP,N),CAP,s)
            a1,y=experiment.truth_blind(r,mask,experiment.join(s,o),text)
            self.assertEqual(first,a1[:N])
            for b,c in zip(x,y,strict=True):
                for m,n in zip(b,c,strict=True):
                    torch.testing.assert_close(m,n[:N],rtol=2.e-4,atol=2.e-4)

    def test_unseen_vs_syntax(self):
        for s,r in HISTORIES:
            line,form=experiment.requests("free",s,r)
            self.assertEqual(form,QUERIES)
            previous,syntax=experiment.requests("syntax",s,r)
            self.assertNotEqual(line,previous)
            self.assertFalse({s for row in form for s in row}&{s for row in syntax for s in row})


if __name__=="__main__":
    unittest.main()
