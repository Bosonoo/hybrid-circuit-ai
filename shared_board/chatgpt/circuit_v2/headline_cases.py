"""HEADLINE. Vary only the instruction for exactly the same two sentences and marks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from functools import lru_cache
from crossfade_cases import pin,word,ARMS
from footlights_cases import HEAD,deck as base
FORMS=tuple(range(4))
MODES=("own","zero","one","two","three","reverse")


@lru_cache(None)
def deck():
    lines={}
    for r in base():
        if r["panel"]!="lines":continue
        j,t=r["j"],r["part"]
        visible=r["line"]
        original,body=visible.split("\n",1)
        k=(j//3)%4
        assert original==HEAD[k][t//2]
        for h in FORMS:
            prefix=HEAD[h][t//2]
            shift=len(word.findall(prefix))-len(word.findall(original))
            line=prefix+"\n"+body
            old=word.findall(visible)
            tokens=word.findall(line)
            def move(sites):
                new=tuple(q+shift for q in sites)
                assert all(tokens[q-1]==old[z-1]for q,z in zip(new,sites,strict=True))
                return new
            u=dict(panel="lines",j=j,part=t,line=line,sites=move(r["sites"]),rival=move(r["rival"]))
            assert (u==r)==(h==k)and len(tokens)<=52
            lines[j,h,t]=dict(**u,form=h,source=k)
    rows=[lines[j,h,t]for j in range(48)for h in FORMS for t in range(4)]
    assert len(set(q["line"]for q in rows))==len(rows)==768
    for i,u in enumerate(rows):
        assert u["sites"]==rows[i^1]["rival"]
        assert u["line"].split("\n",1)[1]==rows[i^2]["line"].split("\n",1)[1]
    return rows


if __name__=="__main__":print(pin(deck()))
