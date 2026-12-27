"""Pair opposing instructions in WORDSPOT. No model or request labels at inference."""
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter
from promptbook_cases import deck,pin,BRANCH
from loom_counts import rows,buckets


def totals():
    data=buckets([q for q in rows("items","wordspotlive")if q["target"]>=0],"seed","arm")
    out=[]
    for (i,a),seq in data.items():
        assert len(seq)==192
        changed=buckets([v for v in seq if v["group"]=="change"],"j")
        pairs=both=same=win=full=0
        for (j,),(u,v)in changed.items():
            msgs=[]
            for q in (u,v):
                text,k=deck()[j][2][BRANCH.index(q["branch"])]
                assert q["target"]==k and q["cue"]==pin(text)
                msgs.append(Counter(re.findall("[a-z]+",text.lower())))
            assert u["target"]!=v["target"]and msgs[0]==msgs[1]
            pairs+=1
            if u["facts"]and v["facts"]:
                both+=1
                same+=u["story"]==v["story"]
                win+=u["problem"]*v["problem"]
                full+=u["strict"]*v["strict"]
        assert pairs==24
        out.append(dict(seed=i,arm=a,total=len(seq),facts=sum(q["facts"]for q in seq),
                    selected=sum(q["facts"]*q["problem"]for q in seq),strict=sum(q["strict"]for q in seq),
                    pairs=pairs,both=both,identical=same,need=win,complete=full))
    assert len(out)==9
    return out


if __name__=="__main__":
    x=totals()
    if sys.argv[1:]==["save"]:
        from report import output
        output("wordspotlive_opposed_001.csv",x)
    assert x==list(rows("opposed","wordspotlive"))
    for v in x:
        if v["arm"]=="evidence":print(v)
