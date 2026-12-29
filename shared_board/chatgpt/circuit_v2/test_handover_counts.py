"""HANDOVER checks that partial retrieval, incorrect authority and missing trials cannot pass."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import handover_counts as study


def trial():
    return dict(selected=3,expected=4,logical=5,depth=4,site=2,read=6,
                inner=1,opposite=0,cue=3,gap=1000)


def template():
    d={}
    for a in study.ARMS:
        for p in (*study.OLD,*study.CHALLENGE,"early","late","direct_stories"):
            d[a,p]=dict(all=18 if a in ("paired","complete")else 12,
                    story=22,inner=42,active_loss=0,inner_loss=0,withheld_loss=0,unwanted=0)
    return d


class Tests(unittest.TestCase):
    def test_observation(self):
        for i in (1,2,3):
            self.assertEqual(study.audit(i),"1ef60105208efb3c9bdfb49b51d7c4bd119041c7645f166ada4a26374b16eca3")
            for j in (1,21):
                with self.assertRaises(AssertionError):study.joined(i,j,[])

    def test_retrieval(self):
        x=trial()
        self.assertEqual(study.score(x,3,2,3,4)["complete"],1)
        for key,v in (("depth",1),("site",3),("inner",0),("selected",2)):
            self.assertEqual(study.score(dict(x,**{key:v}),3,2,3,4)["complete"],0)
        with self.assertRaises(AssertionError):study.score(dict(x,opposite=1),3,2,3,4)
        quiet=dict(x,inner=0,gap=0,expected=0)
        self.assertEqual(study.score(quiet,1,-1,-1,0)["unwanted"],1)
        self.assertEqual(study.score(quiet,0,-1,-1,0)["incorrect_route"],1)

    def test_gate(self):
        self.assertEqual(study.decide(template())["advance"],1)
        for p,key,v in (("known","withheld_loss",1),("fresh","unwanted",1),
                         ("native","active_loss",3),("novel","inner_loss",3),("late","inner",41),
                         ("direct_stories","story",21),("familiar","all",17)):
            s=template()
            s["complete",p][key]=v
            self.assertEqual(study.decide(s)["advance"],0,(p,key,v))
        for a in ("repeat","direct","paired"):
            s=template()
            s[a,"fresh"]["all"]+=1
            self.assertEqual(study.decide(s)["advance"],0)


if __name__=="__main__":unittest.main()
