"""Test SWIVEL by perfect roles, a silent reader, a contact loss and an edited score."""
from pathlib import Path
from unittest import TestCase,main
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from swivel_counts import PANELS, block, summary, solo_change, compare, contrast, pin, FAMILIES,CROSS
from test_stencil_counts import packet


def make(quiet=False):
    out=[]
    for p in PANELS:
        for j in range(24):
            if p=="swivel":
                z=packet("stencil",j,quiet)
                z.update(panel=p,text=pin(block(j)))
            else:z=packet(p,j,quiet)
            out.append(z)
    return out


class Mirror(TestCase):
    def test_active(self):
        good=make()
        rows,totals,words,u,v=summary(1,"voice",good)
        self.assertEqual((len(rows),len(totals),len(words),len(u),len(v)),(288,12,24,9216,288))
        _,pairs=contrast(1,"voice",good[-24:],FAMILIES,CROSS,block)
        for r in pairs:
            self.assertEqual((r["switched"],r["delivered"],r["ordered"]),(96,96,96))
        _,_,_,y,w=summary(1,"move",make(True))
        z=compare((y,w),(u,v),"swivel","scope")
        self.assertEqual((z["repaired"],z["recovered"],z["unsafe"]),(24,384,0))
        good[-6]["l1_3_3"]=-300
        with self.assertRaises(AssertionError):summary(1,"voice",good)

    def test_unopposed(self):
        full=[dict(j=j,text=str(j),decision=j%2) for j in range(48)]
        changed=[dict(r)for r in full]
        for j in (2,3,7):changed[j]["decision"]=2
        self.assertEqual(solo_change(full,changed),dict(lost=1,unsafe=2))
        self.assertEqual(solo_change(changed,full),dict(lost=0,unsafe=0))
        changed[12]["text"]="bad"
        with self.assertRaises(AssertionError):solo_change(full,changed)


if __name__=="__main__":main()
