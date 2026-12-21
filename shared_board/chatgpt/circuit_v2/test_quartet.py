"""QUARTET. Small controlled tapes need no model or private checkpoint."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quartet_measure import splice,EVENTS,grade,summarize,COUNT

ENDS=(" rang the bell."," opened a door."," followed the map."," put it on.")


class Cross(unittest.TestCase):
    def test_sources(self):
        old=(("body",),("bank","read","mix","used","recent","path"))
        new=(("after",),("new","ink","emit","unused","fresh","other"))
        assert splice(old,new,0)==new
        assert len({splice(old,new,m) for m in range(16)})==16
        assert splice(old,new,8)==(("after",),("new","ink","emit","used","fresh","path"))
        assert splice(old,new,7)==(("body",),("bank","ink","emit","unused","recent","other"))
        assert splice(old,new,15)[-1][1:3]==("ink","emit")
        with self.assertRaises(AssertionError):
            splice(old,new,16)

    def test_spelling(self):
        def analyze(sentence,stop=1,mode="aside",valid=1):
            return grade(sentence,stop,"Jo","Don",ENDS,0,2,mode,valid)
        old="Jo"+ENDS[0]
        new="Don"+ENDS[2]
        assert analyze(old)["exact"] and not analyze(old,0)["exact"]
        assert not analyze(old,valid=0)["exact"]
        assert analyze(new)["rival"] and analyze(new)["rival_verb"]
        assert analyze(old,mode="change")["obsolete"]
        assert analyze(new,mode="change")["exact"]
        assert not analyze("Job"+ENDS[0])["word"] and analyze("Job"+ENDS[0])["action"]
        assert not analyze(old+" ")["action"] and not analyze(old+" ")["exact"]
        assert not grade("",1,"Jo","Don",ENDS,-1,1,"pause",0)["action"]

    def test_disentangle(self):
        examples=[]
        for i in range(COUNT):
            group={}
            for ev in EVENTS:
                options=[]
                for mask in range(16):
                    # The bank is the only reason this toy case works. Holding
                    # the owner change against it below is deliberate.
                    text="A"+ENDS[0] if mask&2 else "B"+ENDS[1]
                    z=grade(text,1,"A","B",ENDS,0,1,ev,1)
                    options.append(dict(mask=mask,chosen=3 if i==0 else 0,grade=z))
                group[ev]=dict(route=2 if i!=1 else 0,rows=options)
            examples.append(dict(events=group,accepted=int(i!=2)))
        assert len(summarize(examples[:-1]))==1
        detail=summarize(examples)
        assert len(detail["cases"])==COUNT*16*3
        assert len(detail["factors"])==12
        for r in detail["factors"]:
            assert r["needed"]==int(r["event"]=="aside" and r["factor"]=="bank")
            assert r["average"]==r["single"]==r["all_but"]
        for v in detail["verdict"]:
            assert v["sufficient"]==v["veto"]==int(v["mask"]&2!=0)
            assert v["page"]==1 and v["valid"]==14
            if v["sufficient"]:
                assert v["aside"]==14 and v["selected"]==13
                assert v["change_loss"]==14 and v["lost_act"]==13


if __name__=="__main__":
    unittest.main()
