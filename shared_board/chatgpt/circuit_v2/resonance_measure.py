"""RESONANCE. Form familiarity before grading which of two saved outcomes would help."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resonance_cell as cell
import byheart_measure as base
from autograph_cases import signature,N,DRAWS,STAGE

STYLES=("piece","initial","word")
PROBE=("immediate","later","continue","natural")


def project(rails,book,unaided,records,initial):
    # Only the earlier writer's actual outputs charge h. The message and question
    # affect the original language state, never h. No branch changes the history.
    archive={}
    for d in DRAWS:
        prior=book[str(d)]
        for j in range(N):
            h=cell.append(rails,np.zeros(cell.WIDTH),prior["opening"][j]["text"],initial)
            archive[d,j,"opening"]=h
            for t in set(STAGE.values()):
                archive[d,j,t]=cell.append(rails,h,prior[t][j]["text"],initial)
    values=[]
    for s in records:
        j,d,e=s["j"],s["draw"],s["event"]
        t=STAGE.get(e,"opening")
        h=archive[d,j,t]
        peer=archive[1-d,j,t]
        draft=unaided[str(d)][e]["direct"][j]
        preview=draft["text"][:cell.CAP]
        signals=cell.compare(rails,h,peer,preview,initial)
        assert s["direct_reply"]==signature(draft)
        values.append(dict(s,**signals))
    assert len(values)==168
    return values


def pairs(source,action):
    pool=defaultdict(dict)
    for r,v in zip(source,action,strict=True):
        assert tuple(r[k] for k in ("panel","event","j","draw"))==tuple(v[k] for k in ("panel","event","j","draw"))
        if r["event"] in PROBE:
            pool[r["panel"],r["j"],r["event"]][r["draw"]]=(r,v)
    out=[]
    for (panel,j,e),group in pool.items():
        x,y=group[0],group[1]
        assert x[0]["distinct"]==y[0]["distinct"]
        if x[0]["direct"]:
            x,y=y,x
        a,u=x
        b,v=y
        assert a["distinct"] in (0,1)
        ok=int(a["distinct"] and a["ack"] and b["ack"] and a["direct"]!=b["direct"])
        strict=ok*a["evidence"]
        single=ok*u["look"]*(1-v["look"])
        reverse=ok*v["look"]*(1-u["look"])
        out.append(dict(panel=panel,j=j,event=e,eligible=ok,available=strict,toward=single,
            away=reverse,strict_pick=single*strict,own_repair=single*a["helpful"],
            opposite_loss=reverse*b["costly"],lower=ok*int(a["sim"]<b["sim"]),
            higher=ok*int(a["sim"]>b["sim"]),ties=ok*int(a["sim"]==b["sim"]),
            strict_lower=strict*int(a["sim"]<b["sim"]),strict_higher=strict*int(a["sim"]>b["sim"])))
    assert len(out)==96
    return out


def decide(results):
    z=results["word"]
    scores={k:ans["totals"]["aligned"]["all"]["utility10"] for k,ans in results.items()}
    margin=scores["word"]-max(scores["piece"],scores["initial"])
    r=z["concordance"]
    short=results["initial"]["concordance"]
    assert r["n"]==short["n"]==results["piece"]["concordance"]["n"]
    valid=int(bool(r["n"] and r["match"]>short["match"]))
    return dict(word10=scores["word"],initial10=scores["initial"],piece10=scores["piece"],
               extra10=margin,rank_word=r["match"],rank_initial=short["match"],
               rank_piece=results["piece"]["concordance"]["match"],count=r["n"],
               above_initial=valid,previous_gate=z["decision"]["passed"],
               promoted=int(z["decision"]["passed"] and margin>=20))
