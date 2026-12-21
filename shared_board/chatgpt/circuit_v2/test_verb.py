"""VERB. Ensure that directions of error and the active controls stay distinct."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verb_cases import forms,seal,TRIALS,EVENTS
from verb_measure import conclusions


class Words(unittest.TestCase):
    def test_prompts(self):
        assert seal()=="dbd044907f12aedb993f8a8192407f8195543814e92985c28e8723f02f508551"
        assert len({q.split(" ",1)[1] for g,k,v,q in forms()})==12

    def test_criteria(self):
        controls=[]
        actions=[]
        for g,k,v,q in forms():
            for j in range(12):
                u=int(v=="Name" or g=="page")
                controls.append(dict(policy="mixed",group=g,form=k,verb=v,j=j,active=u,mix=.25*u))
        for h in EVENTS:
            for verb,gate in TRIALS:
                for j in range(12):
                    correct=int(gate!="Name")
                    actions.append(dict(event=h,j=j,verb=verb,gate=gate,object=correct,ended=1,
                        first=correct,printed=1-correct,person=1-correct,requested=0,alternate=0,blocked=0,
                        active=1-correct,reply=correct))
        r=conclusions(controls,actions)["verdict"][0]
        assert r["first"]==12 and r["give"]==r["list_drop"]==36
        assert r["reversed"]==r["recovered"]==r["without"]==24
        assert r["causal"] and r["both"] and not r["general"]
        for x in actions:
            if x["verb"]=="Give":
                x["object"]=0
        r=conclusions(controls,actions)["verdict"][0]
        assert r["causal"] and not r["both"]
        with self.assertRaises(AssertionError):
            conclusions(controls[:-1],actions)
        with self.assertRaises(AssertionError):
            conclusions(controls,actions+actions[:1])


if __name__=="__main__":
    unittest.main()
