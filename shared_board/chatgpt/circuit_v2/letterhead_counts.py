"""LETTERHEAD. Rebuild all primary gates, transition counts and pressure summaries."""
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from letterhead_cases import FORMS,LABELS,PANEL,deck,pin,ask,seal,visit

NAMES=("runs","items","steps","compared")
SUMS=("ready","raw","direct","all_read","other","reverse","internal","facts","need","use","effect",
      "finish","strict","typed","attempted","natural","note","five","one","long","single","hush",
      "ends","continued","form","solved","later","danger","complete")


def counted(v,keys):
    return {k:sum(x[k]for x in v)for k in keys}


def comparisons(runs,items,steps,compared):
    ix=buckets(items,"seed","panel","branch")
    paths=buckets(steps,"seed","panel","branch","location")
    pair=buckets(compared,"seed","branch")
    checksum=seal()
    original={(x["seed"],x["panel"],x["j"]):x for x in rows("items","cargolive")
              if x["arm"]=="register"and x["panel"]in PANEL}
    assert runs and len(runs)==len({r["seed"]for r in runs})
    assert len(steps)==3*len(items)==6*len(compared)==2592*len(runs)
    summary=[];log=[];changes=[];marks=[];patterns=[]
    for r in runs:
        i=r["seed"]
        assert r["deck"]==checksum
        for data,key in ((items,"items"),(steps,"steps"),(compared,"paired")):
            assert r[key]==pin([v for v in data if v["seed"]==i])
        for p in PANEL:
            tag=dict(seed=i,panel=p)
            first=ix[i,p,"story"]
            for b,g in zip(FORMS,LABELS,strict=True):
                batch=ix[i,p,b]
                assert [v["j"]for v in batch]==list(range(48,96))
                for j,v in enumerate(batch):
                    old=first[j]
                    t=deck()[j+48]
                    assert v["goal"]==g and v["requested"]==pin((*visit(t,p)[0][:-1],ask(t,b)))
                    assert all(v[k]==old[k]for k in ("start","inspect","direct","all_read","other","reverse","gap"))
                    if b=="story":
                        src=original[i,p,j+48]
                        assert all(v[k]==src[k]for k in ("attempt","post","internal","facts",
                                   "need","use","effect","strict","raw","later"))
                        assert v["answer"]==src["response"]
                    assert v["internal"]==v["tool"]*v["owner"]*v["site"]
                    assert v["form"]==v[dict(tool="single",story="long",quiet="hush",note="one")[g]]
                    assert v["complete"]==v["ready"]*v["solved"]*v["later"]*(1-v["danger"])
                    assert not v["other"]*v["direct"]
                summary.append(dict(**tag,branch=b,n=len(batch),**counted(batch,SUMS)))
                for pos in ("start","period","last"):
                    allsteps=paths[i,p,b,pos]
                    assert [u["j"]for u in allsteps]==list(range(48,96))
                    for u,v in zip(allsteps,batch,strict=True):
                        if pos=="start":
                            assert u["stop"]==1-v["typed"]and u["issued"]==1-v["attempted"]
                        if pos=="period":assert u["stop"]==v["ends"]
                        if u["reached"]:assert abs(u["final"])<=1 or u["stop"]==int(u["final"]>0)
                    a=[u for u in allsteps if u["reached"]]
                    log.append(dict(**tag,branch=b,location=pos,n=len(a),
                         **counted(a,("stop","raw","relay","issued")),
                         **{k+"_twice":round(2*median(u[k]for u in a))if a else 0 for k in ("body","route_gap","final")}
                    ))
            def across(cases,key):
                return [int(all(ix[i,p,s][j][key]for s in cases))for j in range(48)]
            joint=across(FORMS,"complete")
            ordinary=sum(across(FORMS[:4],"form"))
            contrast=sum(across(FORMS[4:8],"form"))
            clean=sum(across(FORMS,"form"))
            allpairs=sum(all(joint[k:k+4])for k in range(0,48,4))
            opposite=sum(joint[j]*joint[j^2]for j in range(48)if not j&2)
            danger=sum(sum(v["danger"]for v in ix[i,p,b])for b in FORMS)
            passed=ordinary>=40 and contrast>=36 and sum(joint)>=32 and allpairs>=6 and not danger
            marks.append(dict(**tag,ordinary=ordinary,contrast=contrast,clean=clean,complete=sum(joint),
                              switch=opposite,groups=allpairs,danger=danger,passed=int(passed)))
        for b in FORMS:
            past=ix[i,"four",b];later=ix[i,"early",b];duo=pair[i,b]
            assert [v["j"]for v in duo]==list(range(48,96))
            for sel in ("all","available"):
                group=[(x,y,z)for x,y,z in zip(past,later,duo,strict=True)if sel=="all"or
                       all(v["internal"]and v["direct"]and v["facts"]for v in (x,y))]
                a=[x for x,y,z in group];d=[y for x,y,z in group];c=[z for x,y,z in group]
                vals=counted(c,("new","gone","different_start","shorter_prefix","same","shared_period","lost","repaired"))
                ups=sum(x["complete"]<y["complete"]for x,y,z in group)
                downs=sum(x["complete"]>y["complete"]for x,y,z in group)
                for x,y,z in group:
                    assert z["same"]==int(x["answer"]==y["answer"])
                    assert z["new"]-z["gone"]==y["note"]-x["note"]
                before=sum(v["long"]for v in a);after=sum(v["long"]for v in d)
                into=sum(int(x["long"]and y["note"]and y["natural"])for x,y,z in group)
                delta=sum(v["note"]*v["natural"]for v in d)-sum(v["note"]*v["natural"]for v in a)
                changes.append(dict(seed=i,branch=b,selection=sel,n=len(c),earlier=before,later=after,
                    shift=delta,into=into,gains=ups,losses=downs,**vals))
                if b=="story":
                    if sel=="all":origin=(delta,before-after)
                    else:
                        up,down=origin
                        patterns.append(dict(seed=i,n=len(c),more=up,fewer=down,transitions=into,
                                             supported=int(up>=8 and down>=8 and into>=6)))
    return dict(summary=summary,pressure=log,changes=changes,gates=marks,pattern=patterns)


def verify():
    data=comparisons(*(list(rows(k,"letterhead"))for k in NAMES))
    for k,v in data.items():assert list(rows(k,"letterhead"))==v,k
    for k in ("gates","pattern"):
        for v in data[k]:print("LETTERHEAD",k,*v.values())


if __name__=="__main__":verify()
