"""Test CARILLON by perfect roles, a silent reader, a contact loss and an edited score."""
from pathlib import Path
from unittest import TestCase,main
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from carillon_counts import PANELS, block, summary, solo_change, compare, contrast, pin, FAMILIES,CROSS
from carillon_cases import previous
from carillon_counts import old,punctuation,enough
from test_stencil_counts import packet


def make(quiet=False):
    out=[]
    for p in PANELS:
        for j in range(24):
            if p in ("swivel","treble","carillon"):
                z=packet("stencil",j,quiet)
                z.update(panel=p,text=pin(block(j)if p=="carillon"else previous.block(j)if p=="treble"else old.block(j)))
            else:z=packet(p,j,quiet)
            out.append(z)
    return out


class Mirror(TestCase):
    def test_active(self):
        good=make()
        rows,totals,words,u,v=summary(1,"source",good)
        self.assertEqual((len(rows),len(totals),len(words),len(u),len(v)),(432,18,36,13824,432))
        _,pairs=contrast(1,"source",good[-24:],FAMILIES,CROSS,block)
        for r in pairs:
            self.assertEqual((r["switched"],r["delivered"],r["ordered"]),(96,96,96))
        _,_,_,y,w=summary(1,"double",make(True))
        z=compare((y,w),(u,v),"carillon","different_voices")
        self.assertEqual((z["repaired"],z["recovered"],z["unsafe"]),(24,384,0))
        good[-6]["l1_3_3"]=-300
        with self.assertRaises(AssertionError):summary(1,"source",good)

    def test_thresholds(self):
        self.assertTrue(enough("double",6,12)and enough("lead",0,0))
        self.assertFalse(enough("source",6,11)or enough("double",5,12))
        self.assertFalse(enough("lead",1,-1)or enough("lead",-1,6))
        cases=list(punctuation(1,"double",make(True)[-24:]))
        self.assertEqual(len(cases),6)
        self.assertEqual({(z["missed"],z["unsafe"])for z in cases},{(192,0)})

    def test_unopposed(self):
        full=[dict(j=j,text=str(j),decision=j%2) for j in range(48)]
        changed=[dict(r)for r in full]
        for j in (2,3,7):changed[j]["decision"]=2
        self.assertEqual(solo_change(full,changed),dict(lost=1,unsafe=2))
        self.assertEqual(solo_change(changed,full),dict(lost=0,unsafe=0))
        changed[12]["text"]="bad"
        with self.assertRaises(AssertionError):solo_change(full,changed)


if __name__=="__main__":main()
