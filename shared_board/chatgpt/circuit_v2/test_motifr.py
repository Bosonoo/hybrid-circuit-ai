"""MOTIFR. Hand-constructed token coordinates and held histories."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motifr_cell as c
import motif_cell as earlier


class Code:
    def encode(self,token):
        return type("Packets",(),{"ids":[ord(letter) for letter in token]})()


def test():
    rails=c.rc.alphabet()
    table=np.random.default_rng(4410).normal(size=(4096,64))
    lex=c.Codes(Code(),table)
    assert np.array_equal(lex.signal("Lila"),lex.signal("Lila"))
    assert not np.array_equal(lex.signal("Lila")[:64],lex.signal("Lila")[64:])
    lead="Vega took the key."
    rival="Lila took that key."
    other=earlier.history(rails,rival)
    body="she walked in the rain. "*8+"Vega entered the shed."
    q=earlier.trial(rails,lead,body,"Vega","Lila",other,c.NEW[1])
    v={"natural":set(),"positive":set()}
    r,marks=c.project(lex,q,body,True,"Lila",c.NEW[1],v,False)
    assert not any(marks.values()) and v==dict(natural={"Vega"},positive={"Lila"})
    t,next_mark=c.project(lex,q,body,True,"Lila",c.NEW[1],v,True)
    assert next_mark==dict(was_target=1,was_seen=0)
    assert np.array_equal(t["sites"],r["sites"])
    assert np.array_equal(q["normal"],r["normal"][:,:c.PAD])
    assert np.array_equal(r["sites"][0,c.PAD:],r["sites"][2,c.PAD:])
    for arm in c.ARMS:
        w,x=c.fit([r],arm)
        got=c.analyze(t,arm,w,x)
        if arm in c.FITS:
            assert len(w)==len(c.columns(t["normal"][0],arm))+1
        else:
            assert got==earlier.analyze(q,arm,w,x)
        if arm=="blind":
            assert got["v_push"]==got["v_swapped"]
    assert not c.qualify({k:dict(valid=22,timed=0,unscheduled=0,decoy=0,noticed=0,suppressed=0)
                          for k in c.ARMS})


if __name__=="__main__":
    test()
    print("MOTIFR lexical, alignment, transfer, ablation and threshold checks OK")
