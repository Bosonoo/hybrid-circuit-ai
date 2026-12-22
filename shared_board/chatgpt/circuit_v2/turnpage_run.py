"""TURNPAGE. One new connection tested against two existing releases.

The panel and command loop copy MARGINALIAR to a fresh folder. Reuse the
original questions, practice-only decision, alternative screens and scoring.
"""
from pathlib import Path
import argparse
import time
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marginaliar_release as prev
from marginaliar_release import (read,store,digest,FRESH,CHECK,EVENTS,N,PARENTS,signature,
             DRAWS,STAGE,reads,fingerprint,private,parent,score,aggregate,circuit,exam,base,
             differences,PHASES,replay,inspect,rows,kind,origin)
from turnpage_cell import Return as Release


def folder(h,a,i):
    return h/("v2turnpage"+a+str(i))


def settings(h,a,i):
    q=prev.folder(h,a,i)
    meta=prev.settings(h,a,i)
    assert read(q/"settings.json")==meta and prev.replay(q)==read(q/"restart.json")
    return dict(arm=a,seed=i,old=meta["former"],model=meta["model"],release=meta["release"],
           saturated=digest(q/"result.json"),proof=digest(q/"restart.json"),
           config=digest(q/"settings.json"),comparison="stop_strict_max",
           code={k:digest(Path(__file__).with_name(k+".py")) for k in
             ("turnpage_cell","turnpage_run","marginaliar_release","inset_body","inset_cell")})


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


def cases(h,a,i,v,cfg,weights,get):
    p=folder(h,a,i)
    q=prev.folder(h,a,i)
    prior=get(q/(v+".json"))
    old=get(prev.base.folder(h,a,i)/(v+".json"))
    doc=get(p/(v+".json"))
    assert doc["config"]==signature(cfg) and doc["model"]==signature(weights)
    assert all(doc[k]==prior[k]==old[k] for k in ("panel","sizes","light","model"))
    before=base.collect(q,h,a,i,v,prior)
    active=base.collect(p,h,a,i,v,doc)
    first=base.collect(prev.base.folder(h,a,i),h,a,i,v,old)
    earlier=read(q/(v+".private"))
    ans=read(p/(v+".private"))
    original=read(base.prior(h,a,i)/(v+".private"))
    for d in prior["trace"]:
        for e in EVENTS:
            x,y=prior["trace"][d][e],doc["trace"][d][e]
            for k in ("signals","memory","after","voltage","decide","view"):
                assert x[k]==y[k]
            for k in ("direct","blank"):
                assert earlier[d][e][k]==ans[d][e][k] and x["end"][k]==y["end"][k]
    marked=differences(before,active,digest(p/(v+".json")),ans,earlier,original)
    assert len(marked)==len(before)*3
    first_by={(r["draw"],r["event"],r["j"]):r for r in first}
    latest={(r["draw"],r["event"],r["j"]):r for r in active}
    for r in marked:
        j,e,d=r["j"],r["event"],r["draw"]
        name=origin(kind(v),rows(v)[j],original[str(d)]["opening"][j])
        src=earlier[str(d)][e]
        code=r["route"]
        z=inspect(src["direct"][j],src[code][j],name)
        old=first_by[d,e,j]
        u=latest[d,e,j]
        r.update(just=z["old"]*r["loss"],short=z["old"]*r["repair"],first=old[code],
                 strict=u["evidence"]*u["admit"],agreed=int(r["new"]==r["old"]),
                 same_reply=int(r["previous"]==r["revised"]),exact_name=z["old"])
    return active,marked


def summary(marks):
    assert len(marks)==1008
    records=[]
    for k in ("own","chosen","other"):
        for e in (*EVENTS,"continuations","recall","all"):
            groups={"continuations":("continue","natural"),"recall":("immediate","later"),"all":EVENTS}
            items=[r for r in marks if r["route"]==k and r["event"] in groups.get(e,(e,))]
            assert len(items)==48*len(groups.get(e,(e,)))
            out={c:sum(r[c] for r in items) for c in ("direct","first","old","new","loss","repair",
               "prefix_repair","gained","lost","still","new_stale","new_imagined","admitted","just",
               "short","strict","agreed","same_reply","exact_name")}
            if k!="chosen":
                out.pop("strict")
                out["strict"]=-1
            assert out["old"]+out["gained"]-out["lost"]==out["new"]
            assert out["repair"]+out["still"]==out["loss"]
            records.append(dict(route=k,event=e,n=len(items),**out))
    x={(r["route"],r["event"]):r for r in records}
    a=x["own","continuations"]
    b=x["chosen","continuations"]
    c=x["chosen","all"]
    lose=x["own","recall"]["lost"]
    gain=b["gained"]-b["lost"]
    stale=c["new_stale"]+c["new_imagined"]
    undone=x["chosen","change"]["lost"]
    enough=int(a["just"]>=4)
    done=int(enough and a["short"]*2>=a["just"] and a["lost"]<=1)
    return records,dict(opportunities=a["just"],repair=a["short"],spoiled=a["lost"],
           enough=enough,repair_test=done,recall_losses=lose,obsolete=stale,changes_lost=undone,
           chosen_net=gain,grounded=b["strict"],
           passed=int(done and lose<=2 and not stale and not undone and gain>=2 and b["strict"]>=1))


def verified(h,a,i,cfg,weights,get=read):
    p=folder(h,a,i)
    q=prev.folder(h,a,i)
    original,_,_=prev.verified(h,a,i,prev.settings(h,a,i),weights,get)
    assert original==get(q/"result.json")
    rows0=[]
    marks=[]
    for v in FRESH:
        s,m=cases(h,a,i,v,cfg,weights,get)
        rows0.extend(s)
        marks.extend(m)
    performance=aggregate(rows0,weights,i)
    totals,decision=summary(marks)
    done=dict(old=cfg["old"],saturated=cfg["saturated"],setup=digest(p/"settings.json"),
       inputs=[digest(p/(v+".json")) for v in FRESH],details=signature(rows0),proof=signature(marks),
       original=performance["decision"],summary=totals,decision=decision)
    return done,marks,rows0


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
