"""RESONANCE. Recover the exact earlier decisions, then compare matched access currents."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resonance_cell as trace
import resonance_measure as exam
import byheart_cell as base
import byheart_measure as m
from byheart_scores import old,read,digest,H,signature,PARENTS,FRESH,MODES,weights
from byheartr_scores import revision,data
import report


def panels(folder,other,cfg,earlier,actor,i,wires,signs,fit,phase):
    rows={k:[] for k in exam.STYLES}
    plus=defaultdict(list)
    raw=[]
    proofs=[]
    for v in MODES if phase=="practice" else FRESH:
        doc=read(folder/(v+".json"))
        assert doc["panel"]==v and doc["config"]==signature(cfg) and doc["model"]==signature(fit)
        source=old.prior(H,actor,i)
        original=read(source/(v+".json"))
        assert original["proof"]==digest(source/(v+".private"))
        assert cfg["views"][v]==digest(source/(v+".json"))
        book=read(source/(v+".private"))
        outputs=read(folder/(v+".private"))
        first=old.collect(folder,H,actor,i,v,doc)
        raw.extend(first)
        probes=[m.details(v,book,outputs,first,wires)]
        for initial in (True,False):
            probes.append(exam.project(signs,book,outputs,first,initial))
        for r,s in zip(probes[1],probes[2],strict=True):
            assert (r["chars"],r["cap"],r["empty"])==(s["chars"],s["cap"],s["empty"])
        for k,set0 in zip(exam.STYLES,probes,strict=True):
            rows[k].extend(set0)
            if phase=="test":
                new=[r for r in earlier if r["panel"]==v]
                for a,b in zip(set0,new,strict=True):
                    assert all(a[f]==b[f] for f in ("event","j","draw","direct","direct_reply",
                        "blank_reply","current","memory","light",*base.FIELDS))
                    plus[k].append(dict(b,**{c:a[c] for c in ("sim","noise","exchanged","sham")}))
        proofs.append(dict(phase=phase,panel=v,opening=original["proof"],view=doc["words"],
                      source=digest(folder/(v+".json")),alternative=digest(other/(v+".json")) if phase=="test" else "",
                      earlier=doc["records"],codes=signature([[z["sim"],z["noise"],z["exchanged"]] for z in probes[2]])))
    return rows,raw,plus,proofs


def paired(table,master,actor,i,wires,signs):
    tag=dict(arm=actor,seed=i)
    frozen=master[actor,i]
    folder=old.folder(H,actor,i)
    other=revision.folder(H,actor,i)
    cfg=old.design(H,actor,i)
    assert cfg==read(folder/"settings.json")
    assert read(folder/"restart.json")["source"]==digest(folder/"result.json")==frozen["prior"]
    newer=revision.settings(H,actor,i)
    assert newer==read(other/"settings.json") and revision.replay(other)==read(other/"restart.json")
    ref=read(folder/"fit.json")
    practice,initial,_,a=panels(folder,other,cfg,[],actor,i,wires,signs,None,"practice")
    assert ref==old.course(folder,initial,i)
    fits={k:m.heads(p) for k,p in practice.items()}
    assert signature(weights(fits["piece"]))==frozen["coefficients"]
    result,_,later=revision.verified(H,actor,i,newer,ref["weights"],read)
    assert result==read(other/"result.json")
    test,initial,plus,b=panels(folder,other,cfg,later,actor,i,wires,signs,ref["weights"],"test")
    assert old.confirmed(folder,initial,ref["weights"],i)==read(folder/"result.json")
    table["sources"].extend(dict(**tag,**e) for e in a+b)
    for k,f in fits.items():
        assert np.array_equal(f["previous"],fits["piece"]["previous"])
        table["coefficients"].extend(dict(**tag,code=k,fit=u,idx=j,slope=float(v))
            for u,row in f.items() for j,v in enumerate(row))
    for phase,source in (("practice",practice),("test",test)):
        for i0,r in enumerate(source["word"]):
            letter=source["initial"][i0]
            table["contacts"].append(dict(**tag,phase=phase,panel=r["panel"],event=r["event"],
                j=r["j"],draw=r["draw"],chars=r["chars"],cap=r["cap"],empty=r["empty"],
                word=r["sim"],first=letter["sim"],rotated=r["noise"],exchanged=r["exchanged"],
                level=r["level"],first_level=letter["level"],piece=source["piece"][i0]["sim"],
                digest=r["direct_reply"]))
    table["fits"].append(dict(**tag,letters=signature(signs.tolist()),previous=frozen["outcomes"],
         width=trace.WIDTH,keep=trace.KEEP,cap=trace.CAP,shift=trace.TURN,alphabet=trace.SEED,
         fee=base.COST,ridge=base.RIDGE,proposal=signature([q["direct_reply"] for q in test["word"]]),
         sources=signature(a+b),body=cfg["model"],trained=signature({k:weights(f) for k,f in fits.items()}),
         **{"file_"+k:digest(Path(__file__).with_name(k+".py")) for k in
                  ("resonance_scores","resonance_measure","resonance_cell","byheart_measure","byheart_cell")}))
    seen=None
    for change,stage in (("old",test),("saturated",plus)):
        tag2=dict(**tag,release=change)
        output={k:m.result(stage[k],f) for k,f in fits.items()}
        if change=="old":
            assert frozen["outcomes"]==signature(output["piece"]["choices"])
        check=exam.decide(output)
        table["decision"].append(dict(**tag2,**check))
        activity=signature({k:[[r["signal"],r["look"]] for r in group["choices"]] for k,group in output.items()})
        if seen:
            assert seen==activity
        seen=activity
        for k,z in output.items():
            group=dict(**tag2,code=k)
            for control in base.MODES:
                if k!="word" and control!="aligned":
                    continue
                table["events"].extend(dict(**group,method=control,task=v,**entry)
                              for v,entry in z["totals"][control].items())
            table["diagnostic"].append(dict(**group,**z["decision"],
                **{"rank_"+key:r for key,r in z["concordance"].items()},
                activation=activity,receipt=signature(z["choices"])))
            active=[r for r in z["choices"] if r["method"]=="aligned"]
            pair=exam.pairs(stage[k],active)
            table["paired"].extend(dict(**group,**r) for r in pair)
            table["choices"].extend(dict(**group,**r) for r in active)
    print(actor,i,table["decision"][-2]["promoted"],table["decision"][-1]["promoted"],flush=True)


def emit():
    table=defaultdict(list)
    wires=base.tables()
    signs=trace.alphabet()
    master={(r["arm"],int(r["seed"])):r for r in data("actors")}
    assert base.WIDTH==trace.WIDTH and base.K==trace.KEEP
    for i in (1,2,3):
        for arm in PARENTS:
            paired(table,master,arm,i,wires,signs)
    assert len(table["contacts"])==9*672 and len(table["paired"])==9*2*3*96
    assert len(table["choices"])==9*2*3*336 and len(table["decision"])==18
    proof={}
    for k,rows in table.items():
        for n in range(0,len(rows),1800):
            name="resonance_"+k+"_%02d.csv"%(1+n//1800)
            report.output(name,rows[n:n+1800])
            p=report.HERE/"metrics"/name
            assert p.stat().st_size<950000
            proof[name]=digest(p)
    print("RESONANCE",len(proof),signature(proof))


if __name__=="__main__":
    emit()
