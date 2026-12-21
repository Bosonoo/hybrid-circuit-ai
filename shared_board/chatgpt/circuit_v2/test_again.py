"""AGAIN. Component tests and synthetic controls before the public recount."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from again import tick,visit,chance,PHASES


def fixture():
    t=dict(version="signal")
    s={("signal",0):dict(starts=1,chat=1,cancel=1,change=1,proposed=0,acted=0,
                           wrote=0,misplaced=0,fault=0,stuck=0,switch=1)}
    v={}
    for ph in PHASES:
        file=int(ph in ("aside","neutral"))
        v["signal",0,ph]=dict(request_ok=1,active=1,reached=1,choice=3*file,move=3*file,
            choice_match=1,unassisted=1-file,forecast=1-file,wanted_file=file,opened=file,
            consult=file,right=1,read_right=file,gained=file,sensitive=file,
            seen_blank=file,silent_blank=file,verified=file)
    return t,s,v


class Again(unittest.TestCase):
    def test_interruption(self):
        tag,hist,rows=fixture()
        case=list(visit(tag,0,hist,rows))[1]
        self.assertTrue(case["all_safe"])
        rows["signal",0,"aside"].update(silent_blank=0,verified=0)
        case=list(visit(tag,0,hist,rows))[1]
        self.assertEqual((case["transfer"],case["strong"]),(1,0))

    def test_earlier(self):
        tag,hist,rows=fixture()
        rows["signal",0,"intact"].update(unassisted=0)
        hist["signal",0].update(switch=0)
        case=list(visit(tag,0,hist,rows))[1]
        self.assertEqual((case["rescues"],case["strong"]),(1,0))

    def test_collateral(self):
        tag,hist,rows=fixture()
        hist["signal",0].update(wrote=1)
        case=list(visit(tag,0,hist,rows))[1]
        self.assertEqual((case["also_other"],case["all_safe"]),(1,0))

    def test_rotations(self):
        def r(g,a,b,ok=1):
            return dict(valid=ok,form=g,actual=a,opportunity=b)
        z=[r(0,1,1),r(0,0,1),r(0,1,0),r(1,1,1),r(1,0,0,0)]
        self.assertAlmostEqual(chance(z),4/3+1)
        self.assertEqual(chance([]),0)
        self.assertEqual(chance([r(1,1,1)]*3+[r(2,0,1)]),3)


if __name__=="__main__":
    unittest.main()
