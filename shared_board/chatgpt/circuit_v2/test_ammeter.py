"""AMMETER. Known policy-free examples, incorrect alternatives, missing twins and negative controls."""
from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ammeter_counts as c
from ammeter_math import SITES,SCALE,PAIR,signal,pressure,contrast


def cell(phase=1,person=2.,event=7.):
    return {(r,w):[event*(-1)**r,person*(-1)**w,phase*(-1)**(w+r)]for r,w in PAIR}


class Check(unittest.TestCase):
    def test_person_transfer_interaction(self):
        self.assertEqual(contrast(cell()),((7.,0.,0.),(0.,2.,0.),(0.,0.,1.)))
        a=signal(cell(),cell())
        self.assertEqual(a["cosine"],SCALE)
        self.assertEqual(a["share0"],round(SCALE/54))
        self.assertEqual(signal(cell(),cell(-1))["cosine"],-SCALE)
        absent=signal(cell(),cell(0))
        self.assertEqual(absent["available"],0)
        self.assertEqual(absent["cosine"],0)
        with self.assertRaises(AssertionError):contrast({(1,1):[1]})

    def test_third_outranks_both(self):
        z=pressure(3,2,8,False,False)
        self.assertEqual((z["preferred"],z["won"],z["third"],z["loss"]),(1,0,1,5*SCALE))
        z=pressure(3,3,3,False,False)
        self.assertEqual((z["preferred"],z["tie"],z["third"]),(0,1,0))
        with self.assertRaises(AssertionError):pressure(1,4,4,True,False)

    def test_amount_cannot_determine_direction(self):
        both=[]
        for r,w in PAIR:
            want,opp=r^w,1-(r^w)
            a=pressure(0 if want else 1,1 if want else 0,1,want==0,want==1)
            both.append(dict(rev=r,person=w,desired=want,opposing=opp,first=0,start=int(want==0),ok=int(want==0),
                             voice=1,**{"raw_"+k:v for k,v in a.items()}))
        y=c.group({},both,"raw",1)
        self.assertEqual((y["signed"],y["switch"],y["all_four"],y["exact"]),(0,0,0,2))
        with self.assertRaises(AssertionError):c.group({},both[:-1],"raw",1)
        with self.assertRaises(AssertionError):c.group({},both[::-1],"raw",1)

    def test_missing_negative_twin(self):
        with self.assertRaises(AssertionError):c.summarize({},[{}]*47)
        with self.assertRaises(AssertionError):c.compare({},"parent",[{}]*48,[])


if __name__=="__main__":unittest.main()
