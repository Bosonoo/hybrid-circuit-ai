"""Verify BROCADE case, grader and negative controls with no model or training data."""
from pathlib import Path
import sys,random,collections,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as g
from brocade_counts import c,check


def screens():
    counted=collections.Counter()
    for i in range(1,4):
        check.tests(i)
        for j in range(1,check.STEPS+1):
            for turns in c.train(i,j)[:2]:
                _,reply,task,roles,_=turns[-2]
                assert task=="story"
                other=("zz","YY","qq")
                def grade(text,ended=True,goal=False):
                    return g.content(text,(roles,other),goal,(set(),set()),ended)["story"]
                text=c.text(reply,roles)
                assert grade(text)==1
                counted["tales"]+=1
                # Role changes leave the syntax, fact count and wrapping intact.
                for q in range(3):
                    changed=list(roles)
                    changed[q]=other[q]
                    assert not grade(c.text(reply,changed))
                    counted["swaps"]+=1
                assert not grade(text,False)
                assert not grade(text+" "*2+text+" "+text)
                assert not grade(text,True,True)
                counted["other"]+=3
                sent=re.split(r"(?<=\.) ",text)
                assert len(sent)==5
                sent[2],sent[3]=sent[3],sent[2]
                counted["reordered_accepted"]+=grade(" ".join(sent))
    # Include a specific goal request and one punctuation-only failure.
    truth=(("lamp","Lucy","park"),("rope","Ben","lake"))
    msg=("At the park a child was trying to put on a play for the other children. "
         "It was getting dark by the time everyone arrived. Lucy held the lamp by the sheet. "
         "A huge shadow appeared and made the whole crowd laugh.")
    assert g.content(msg,truth,True,(set(),set()),True)["story"]==1
    assert not g.content(msg[:-1],truth,True,(set(),set()),True)["story"]
    assert not g.content(msg.replace("Lucy","Ben"),truth,True,(set(),set()),True)["story"]
    print("BROCADE screens",dict(counted))
    assert counted["reordered_accepted"]==0


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    screens()
    if len(sys.argv)>1:
        assert sys.argv[1:]==["--scores"]
        g.verify()
