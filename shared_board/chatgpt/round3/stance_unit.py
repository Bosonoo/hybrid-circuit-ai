"""Check the new examiners on fabricated ideal and broken records before evaluation."""
from pathlib import Path
import re
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stance_report import (Fresh,expected,reference,compare,N,PAIRS,SALTS,POLARITY,ACTIONS,
                           digest,encode)
from stance_grade import (CANVAS_SALTS,Later,deck,EITHER,judge,SCOPE_SALTS,UNKNOWN)
from stance_window import CHECKS,standard
from stance_lessons import words,lesson
from choice_world import TEST_OR
from canvas_unit import synthetic,check
from glyph_cell import canvas


def inhibition():
    for s in SALTS:
        case=Fresh(s)
        g=expected(case)
        first=dict(signature=digest(encode(case.setup()[1][0])),
                   out=[reference(g,"rename","allow",i,0) for i in range(N)])
        second=dict(signature=digest(encode(case.setup()[2][0])),
                   out=[reference(g,"rename","allow",i,1) for i in range(N)])
        for i in range(N):
            first["out"][i][7]=g["a"][i]
            second["out"][i][7]=g["b"][i]
        records=dict(initial=[first,second],proof=case.proof,answers={})
        for k in ACTIONS:
            for p in POLARITY:
                q=case.messages(k,p)
                assert all(standard(v)==v for v in q)
                item=[reference(g,k,p,i,0) for i in range(N)]
                records["answers"][k+"_"+p]=dict(signature=digest(encode(q)),out=item)
                actual=compare(case,g,records,k,p)
                assert actual["exact"].sum()==actual["taught"].sum()==N
                if p=="allow":
                    item[-1][-1]=[1]*6
                    assert compare(case,g,records,k,p)["exact"].sum()==N-1
        print("contact fixture",s)
    for s in SCOPE_SALTS:
        w=Fresh(s)
        for k in ACTIONS:
            assert w.challenge(k,True)!=w.challenge(k,False)


def alternative(s,k):
    work=deck(s,k)
    lines,items=work
    pictures=canvas(items.picture).flatten(2)
    pos=[[24,24] for _ in range(N)]
    initial=[]
    trials=[]
    for j in range(7):
        step=dict(start=pos,finish=[],actions=[],cap=[False]*N,active=[False]*N,words=[])
        for i,row in enumerate(lines):
            text=row[j].answer
            step["words"].append(text.capitalize()+"." if text else UNKNOWN)
            ink=set(torch.where(pictures[i,j]>0)[0].tolist())
            path,end=synthetic(pos[i],ink,-1)
            step["actions"].append(path)
            step["finish"].append(end)
        pos=step["finish"]
        (initial if j<4 else trials).append(step)
    rec=dict(proof=digest(*items),initial=initial,
             trials={"ordinary":trials,"cut":[dict(v,words=[UNKNOWN]*N) for v in trials]})
    d=dict(tag="C1",familiar={f"{s}_{k}":rec})
    assert judge(d,work,s,k,[])["passed"]==1
    trials[1]["words"][N-1]="Incorrect."
    new=judge(d,work,s,k,[])
    assert new["joint"]==100-100/PAIRS and new["first"]==100
    print("choice fixture",s,k)


def audit():
    masks=[re.compile(" ".join(words(t.format(a="blankterm",b="blankterm"))).replace(
          "blankterm","[a-z]+")) for t in TEST_OR]
    for seed in (1,2,3):
        rows,_=lesson(seed)
        practice={" ".join(words(e.text)) for row in rows for e in row}
        hits=[q for q in practice if any(w.fullmatch(q) for w in masks)]
        print("either/or patterns in practice",seed,len(hits),hits[:3])
        assert not hits


if __name__=="__main__":
    torch.set_num_threads(1)
    inhibition()
    for s in CANVAS_SALTS:
        for k in EITHER:
            alternative(s,k)
        for k in CHECKS:
            w=Later(s,k)
            if k=="new":
                # The old teacher test always expects a donor arm.
                # Enable that scoring branch on this synthetic fixture only.
                w.style="long"
                check(w)
    audit()
