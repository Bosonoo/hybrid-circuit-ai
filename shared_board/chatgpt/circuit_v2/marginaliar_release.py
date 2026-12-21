"""MARGINALIAR. When the page has finished a word, return control to the writer."""
from pathlib import Path
from collections import defaultdict
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marginalia_run as base
from marginalia_run import (read,store,digest,FRESH,CHECK,EVENTS,N,PARENTS,signature,
              DRAWS,STAGE,reads,fingerprint,private,parent,score,aggregate,circuit,exam)
from marginalia_measure import FEATURES,seal
from autograph_cases import rows,kind,origin
from endmark import inspect

RELEASE=40.
FILES=("marginaliar_release","endmark","refrain_run")
PHASES=("test","restart")


class Release:
    """One ablation of the inherited connection. No extra activation at the readout."""
    def __init__(self,field):
        self.initial=field.initial
        self.deposit=field.deposit
        self.currents=field.currents
        self.combine=field.combine
        self.read=field.attend

    def attend(self,bank,cue):
        old=self.read(bank,cue)
        return old._replace(release=torch.full_like(old.release,RELEASE))


def folder(h,a,i):
    return h/("v2marginaliar"+a+str(i))


def settings(h,a,i):
    p=base.folder(h,a,i)
    cfg=base.design(h,a,i)
    assert cfg==read(p/"settings.json")
    old=read(p/"result.json")
    assert old["settings"]==digest(p/"settings.json")
    assert old["fit"]==digest(p/"fit.json")
    assert read(p/"restart.json")["source"]==digest(p/"result.json")
    return dict(arm=a,seed=i,former=digest(p/"result.json"),restarted=digest(p/"restart.json"),
                previous=signature(cfg),weight=old["fit"],model=cfg["model"],release=RELEASE,seal=seal(),
                code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def differences(before,after,check,raw,old_tape,authored):
    marks=[]
    for x,y in zip(before,after,strict=True):
        for k in (*FEATURES,"panel","draw","event","j","light","memory","valid","ack",
                  "direct_reply","blank_reply","direct","admit","current","origin"):
            assert x[k]==y[k],k
        v=x["panel"]
        d,e,j=str(x["draw"]),x["event"],x["j"]
        dest=old_tape[d][e]
        source=authored[d]["opening"][j]
        name=origin(kind(v),rows(v)[j],source)
        assert x["origin"]==(signature(name) if name else "")
        for key in ("chosen","own","other"):
            previous=dest[key][j]
            revised=raw[d][e][key][j]
            baseline=dest["direct"][j]
            assert signature(revised)==y[key+"_reply"] and signature(previous)==x[key+"_reply"]
            detail=inspect(baseline,previous,name)
            delta=inspect(previous,revised,name)
            miss=x["direct"]*(1-x[key])
            r=dict(panel=v,event=e,draw=int(d),j=j,route=key,admitted=x["admit"],
                   direct=x["direct"],old=x[key],new=y[key],early=detail["old_prefix_stop"],
                   loss=miss,repair=miss*y[key],prefix_repair=miss*y[key]*detail["old_prefix_stop"],
                   gained=(1-x[key])*y[key],lost=x[key]*(1-y[key]),still=miss*(1-y[key]),
                   old_wrong=x[key+"_stale"],new_wrong=y[key+"_stale"],
                   new_stale=y[key+"_stale"]*(1-x[key+"_stale"]),
                   new_imagined=y[key+"_imagined"]*(1-x[key+"_imagined"]),
                   previous=x[key+"_reply"],revised=y[key+"_reply"],reference=x["direct_reply"],
                   evidence=check,**{"difference_"+k:v for k,v in delta.items()})
            marks.append(r)
    return marks


def load(h,a,i,v,cfg,weights,get=read):
    p=folder(h,a,i)
    q=base.folder(h,a,i)
    earlier=get(q/(v+".json"))
    former=get(q/"result.json")
    assert digest(q/(v+".json"))==former["tests"][FRESH.index(v)]
    before=base.collect(q,h,a,i,v,earlier)
    doc=get(p/(v+".json"))
    assert doc["config"]==signature(cfg) and doc["model"]==signature(weights)
    assert doc["panel"]==v and doc["sizes"]==earlier["sizes"]
    assert doc["light"]==earlier["light"]
    after=base.collect(p,h,a,i,v,doc)
    old_text=read(q/(v+".private"))
    new_text=read(p/(v+".private"))
    auth=read(base.prior(h,a,i)/(v+".private"))
    for d in earlier["trace"]:
        for e in EVENTS:
            original=earlier["trace"][d][e]
            fresh=doc["trace"][d][e]
            for k in ("signals","memory","after","voltage","decide","view"):
                assert original[k]==fresh[k]
            assert old_text[d][e]["direct"]==new_text[d][e]["direct"]
    return before,after,differences(before,after,digest(p/(v+".json")),new_text,old_text,auth)


def panel(h,a,i,v,writer,light,tiles,counts,weights,cfg,again):
    p=folder(h,a,i)
    f=p/(v+".json")
    if not again and f.is_file():
        return
    t=time.monotonic()
    book=base.prior(h,a,i)
    old,proof=parent.paper(book,v,read(book/"settings.json"))
    states,story=base.opening(writer,i,v)
    screen=base.Screen(light,tiles,story)
    tape={}
    trace={}
    data=f.with_suffix(".private")
    if again:
        doc=read(f)
        original=read(data)
        assert digest(data)==doc["words"]
    for d in DRAWS:
        k=str(d)
        assert all(story[k][b]==old[k][b] and fingerprint(states[k][b])==proof["trace"][k][b]
                   for b in story[k])
        tape[k]={}
        trace[k]={}
        for e in EVENTS:
            if again and (v,d,e) not in CHECK:
                continue
            s=states[k][STAGE.get(e,"opening")]
            ans,z=exam(writer,v,s,screen,reads(i,v,d),d,e,weights)
            if again:
                assert ans==original[k][e] and z==doc["trace"][k][e]
            else:
                tape[k][e],trace[k][e]=ans,z
        assert all(fingerprint(states[k][b])==proof["trace"][k][b] for b in story[k])
    if again:
        return
    assert len(screen.trace)==N*3
    private(data,tape)
    store(f,dict(words=digest(data),panel=v,model=signature(weights),config=signature(cfg),
       seconds=time.monotonic()-t,records=signature(score(v,story,tape,trace)),trace=trace,
       light=[screen.trace[b] for b in sorted(screen.trace)],sizes=counts))


def decision(marks,gate):
    assert len(marks)==1008
    totals=[]
    for e in EVENTS:
        for k in ("own","chosen","other"):
            sub=[r for r in marks if (r["event"],r["route"])==(e,k)]
            assert len(sub)==48
            nums={n:sum(x[n] for x in sub) for n in
                  ("admitted","direct","old","new","early","loss","repair","prefix_repair","gained",
                   "lost","still","old_wrong","new_wrong","new_stale","new_imagined")}
            assert nums["old"]+nums["gained"]-nums["lost"]==nums["new"]
            assert nums["repair"]+nums["still"]==nums["loss"]
            totals.append(dict(event=e,route=k,total=len(sub),**nums))
    z={(r["event"],r["route"]):r for r in totals}
    compulsory=z["natural","own"]
    enough=int(compulsory["loss"]>=4)
    stop=int(enough and compulsory["repair"]*2>=compulsory["loss"] and
             compulsory["lost"]<=1 and z["later","own"]["lost"]<=2)
    choice=z["natural","chosen"]
    gain=sum(r["gained"]-r["lost"] for r in marks if
        r["route"]=="chosen" and r["event"]=="natural" and r["panel"]=="begin")
    no_new=not any(r["new_stale"] or r["new_imagined"] or
                   (r["event"]=="change" and r["lost"]) for r in marks if r["route"]=="chosen")
    return totals,dict(losses=compulsory["loss"],repairs=compulsory["repair"],
        prefix=compulsory["prefix_repair"],hurt=compulsory["lost"],enough=enough,narrow=stop,
        rescued=choice["gained"],delayed_lost=z["later","own"]["lost"],selected_net=gain,
        changes_still=z["change","own"]["still"],safe=int(no_new),
        old_gate=gate["passed"],general=int(gate["passed"] and no_new and gain>=4))


def verified(h,a,i,cfg,weights,get=read):
    p=folder(h,a,i)
    q=base.folder(h,a,i)
    before=[]
    records=[]
    marks=[]
    for v in FRESH:
        cached,new,both=load(h,a,i,v,cfg,weights,get)
        before.extend(cached)
        records.extend(new)
        marks.extend(both)
    assert base.confirmed(q,before,weights,i)==get(q/"result.json")
    perf=aggregate(records,weights,i)
    stats,passage=decision(marks,perf["decision"])
    done=dict(old=cfg["former"],setup=digest(p/"settings.json"),panels=[digest(p/(v+".json")) for v in FRESH],
              details=signature(records),proof=signature(marks),original=perf["decision"],totals=perf["summary"],
              summary=stats,decision=passage)
    return done,marks,records


def replay(p):
    return dict(source=digest(p/"result.json"),checks=[list(r) for r in CHECK],repeated=len(CHECK)*N)


@torch.inference_mode()
def run(h,a,i,phase):
    cfg=settings(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    if phase=="test" and not (p/"settings.json").exists():
        store(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    fit=read(base.folder(h,a,i)/"fit.json")["weights"]
    writer,light,tiles,counts=circuit(h,a,i,base.design(h,a,i))
    writer.field=Release(writer.field)
    again=phase=="restart"
    for v in FRESH:
        panel(h,a,i,v,writer,light,tiles,counts,fit,cfg,again)
        print(a,i,v,phase,flush=True)
    done,_,_=verified(h,a,i,cfg,fit)
    f=p/"result.json"
    if not again and not f.is_file():
        store(f,done)
    assert read(f)==done
    if again:
        if not (p/"restart.json").exists():
            store(p/"restart.json",replay(p))
        assert read(p/"restart.json")==replay(p)
    print(a,i,phase,done["decision"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=PHASES)
    run(**vars(cli.parse_args()))
