"""CARTPATH. Require both appropriate endings and no continuation credit from the prefix."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cartpath_cases import ARMS,prefix,check,deck,c,ACTION,EVENTS
from cartpath_counts import classify


def test():
    assert check()=="b05f28a3882a0289d5380c93e2e2cff180b7f35a5cde6f30e99686577bf24866"
    for z in deck()[48:]:
        ev=EVENTS[z[1][z[3]]]
        for k in ARMS:
            pre=prefix(z,k)
            assert not classify(pre,z,k,True,0)["complete"]
            for j in (0,1):
                t=prefix(z,"close"+str(j))if k=="free"else pre
                if k.startswith("start"):
                    t+=" "+c.text(ACTION[2],z[6][0])+" "+ev.result.capitalize()+"."
                t+=" "+ev.finish[j]
                v=classify(t,z,k,True,0)
                assert v["chosen"]==j and not v["missing"]
                assert v["complete"]==int(k=="free"or k.endswith(str(j)))
                assert v["rival"]==int(k.endswith(str(1-j)))
                for wrong,end,invalid in ((t,False,0),(t,True,1),(t+" But no.",True,0),
                       (t.replace(ev.result.capitalize(),"Nobody moved"),True,0)):
                    assert not classify(wrong,z,k,end,invalid)["complete"]
    print("CARTPATH 48 requests, all eight arms, alternatives, missing answers, raw violations and stops checked.")


if __name__=="__main__":test()
