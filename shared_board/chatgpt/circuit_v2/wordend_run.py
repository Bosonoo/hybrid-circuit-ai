"""WORDEND. Frozen handback check. Read only previous simulated sources."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marginalia_run as base
import marginaliar_release as release
from marginalia_run import digest,store,read,signature,fingerprint
from autograph_cases import origin,kind,rows,is_exact
from wordend_cell import DIGITS,listen,STOP,EPS

VARIANTS=("old","saturated")
PAIRS=(base,release)
FILES=("wordend_cell","wordend_run","inset_body","inset_cell","marginaliar_release","marginalia_run",
       "marginalia_measure","autograph_cases","selfname_cases","refrain_run","book_reply")


def folder(h,a,i):
    return h/("v2wordendnative"+a+str(i))


def config(h,a,i):
    cfg=release.settings(h,a,i)
    p=release.folder(h,a,i)
    assert read(p/"settings.json")==cfg and read(p/"restart.json")==release.replay(p)
    return dict(arm=a,seed=i,old=cfg["former"],new=digest(p/"result.json"),
         original_config=cfg["previous"],new_config=digest(p/"settings.json"),
         refresh=digest(p/"restart.json"),model=cfg["model"],gate=cfg["release"],
         digits=DIGITS,tolerance=EPS,engine=str(torch.__version__),
         code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def sources(h,a,i,v,get):
    source=base.prior(h,a,i)
    initial=get(source/(v+".private"))
    meta=get(source/(v+".json"))
    assert meta["proof"]==digest(source/(v+".private"))
    sets=[]
    for item in PAIRS:
        p=item.folder(h,a,i)
        f=p/(v+".private")
        answers=get(f)
        z=get(f.with_suffix(".json"))
        assert z["words"]==digest(f)
        data=base.score(v,initial,answers,z["trace"])
        assert z["records"]==signature(data)
        ix={(r["draw"],r["event"],r["j"]):r for r in data}
        assert len(ix)==len(data)==168
        sets.append((answers,z,ix))
    return initial,meta,sets


def expose(author,light,tiles,h,a,i,v):
    original=author.field
    states,story=base.opening(author,i,v)
    first,proof,sources0=sources(h,a,i,v,read)
    screen=base.Screen(light,tiles,story)
    records=[]
    for d in base.DRAWS:
        k=str(d)
        assert all(story[k][b]==first[k][b] and
                   fingerprint(states[k][b])==proof["trace"][k][b] for b in story[k])
        for e in base.EVENTS:
            state=states[k][base.STAGE.get(e,"opening")]
            present=fingerprint(state)
            currents,stage=author.proposed(state,[base.asks(v)[e]]*base.N)
            for version,field,source in zip(VARIANTS,(original,release.Release(original)),sources0,strict=True):
                replies,details,_=source
                trace=details["trace"][k][e]
                assert trace["signals"]==currents.tolist() and trace["memory"]==present
                assert trace["after"]==fingerprint(stage[1])
                author.field=field
                try:
                    evidence=listen(author,stage,lambda j:screen.view(d,j),replies[k][e]["own"])
                finally:
                    author.field=original
                assert trace["view"]==[screen.trace[d,j]["codes"] for j in range(base.N)]
                assert trace["after"]==fingerprint(stage[1])
                for j,row in enumerate(evidence):
                    records.append(dict(version=version,draw=d,event=e,j=j,receipt=trace["memory"],
                                   image=trace["view"][j],steps=row))
            assert present==fingerprint(state)
        print(v,k,len(records),flush=True)
    assert len(records)==336
    return records


def inspect(h,a,i,v,records,get=read):
    story,proof,sets=sources(h,a,i,v,get)
    seen=set()
    measures=[]
    points=[]
    assert len(records)==336
    for r in records:
        d,e,j,version=r["draw"],r["event"],r["j"],r["version"]
        k=str(d)
        tag=version,d,e,j
        assert tag not in seen
        seen.add(tag)
        tapes,doc,ref=sets[VARIANTS.index(version)]
        truth=ref[d,e,j]
        data=tapes[k][e]
        assert r["receipt"]==truth["memory"] and r["image"]==truth["light"]
        intro=story[k]["opening"][j]
        name=origin(kind(v),rows(v)[j],intro)
        old=sets[0][0][k][e]
        reply=data["own"][j]
        before=old["own"][j]
        plain=data["direct"][j]
        assert plain==old["direct"][j]==data["blank"][j]
        ids=reply["ids"]
        n=len(ids)
        old_piece=before["ids"]
        spoken=ids+([STOP] if reply["reason"]=="end" else [])
        assert len(r["steps"])==min(len(spoken),DIGITS)
        meta=dict(panel=v,version=version,draw=d,event=e,j=j)
        for pos,z in enumerate(r["steps"]):
            assert z["pos"]==pos and z["prefix"]==signature(ids[:pos])
            assert z["stop"]==int(spoken[pos]==STOP) and z["residual"]<=EPS
            assert z["same_probability"] or z["tie"]
            if version=="saturated":
                assert z["release_logit"]==release.RELEASE
            if z["oppose"] and not z["tie"]:
                assert z["beyond"]==z["stop"] and z["boundary"]>=0.
            points.append(dict(**meta,**z))
        terminated=bool(r["steps"] and r["steps"][-1]["stop"])
        last=r["steps"][-1] if terminated else {}
        loss=int(e in ("continue","natural") and truth["direct"] and is_exact(name,before))
        exact=int(is_exact(name,reply))
        same=int(exact and ids==old_piece)
        body=int(terminated and not last["body_end"])
        threshold=int(terminated and last["oppose"] and last["beyond"] and not last["tie"])
        changed=int(terminated and last["suppress_change"] and not last["tie"])
        requested=int(e in ("immediate","later") and truth["own"] and exact)
        assert not loss or version!="old" or same
        out=dict(**meta,origin=truth["origin"],receipt=r["receipt"],image=r["image"],
           valid=truth["valid"],response=signature(reply),unassisted=truth["direct"],
           visible=truth["own"],earlier=sets[0][2][d,e,j]["own"],prior_loss=loss,
           fixed=loss*truth["own"],still=loss*exact,matched_prefix=loss*same,
           same_as_direct=int(ids==plain["ids"][:n] and len(plain["ids"])>=n),
           pieces=n,measured=int(terminated),asks_short=requested,short_at_stop=requested*int(terminated),
           native_go=loss*same*body,over_gate=loss*same*threshold,suppress_go=loss*same*changed,
           collateral=requested*changed,native_short=requested*body,
           end_weight=last.get("weight",-1.),end_boundary=last.get("boundary",-1.),
           end_body=last.get("writer_stop",-1.),end_page=last.get("paper_stop",-1.),
           end_release=last.get("release",-1.),end_conflict=last.get("oppose",0),
           end_change=changed,spelling=int(is_exact(name,reply)),measured_pieces=len(r["steps"]))
        measures.append(out)
    assert len(seen)==336
    return measures,points


def audit(h,a,i,cfg,get=read):
    p=folder(h,a,i)
    totals=[]
    points=[]
    emits=[]
    for v in base.FRESH:
        path=p/(v+".json")
        doc=get(path)
        assert doc["config"]==signature(cfg)
        measures,steps=inspect(h,a,i,v,doc["rows"],get)
        emits.append(digest(path))
        totals.extend(measures)
        points.extend(steps)
    assert len(totals)==672
    keys=("unassisted visible earlier prior_loss fixed still matched_prefix measured asks_short short_at_stop "
          "native_go over_gate suppress_go collateral native_short measured_pieces").split()
    rows=[]
    for method in VARIANTS:
        for event in (*base.EVENTS,"all"):
            q=[x for x in totals if x["version"]==method and event in ("all",x["event"])]
            pts=[x for x in points if x["version"]==method and event in ("all",x["event"])]
            assert len(q)==(336 if event=="all" else 48)
            rows.append(dict(version=method,event=event,n=len(q),**{k:sum(x[k] for x in q) for k in keys},
                      rounded=sum(1-x["same_probability"] for x in pts),near=sum(x["tie"] for x in pts),
                      max_error=max(x["residual"] for x in pts),max_gap=max(x["precision_gap"] for x in pts),
                      precision_count=sum(x["precision_gap"]>EPS for x in pts),masked=sum(x["blocked"] for x in pts)))
    result=dict(arm=a,seed=i,config=digest(p/"settings.json"),draws=emits,measures=signature(totals),
                points=signature(points),answer_count=len(totals),observations=len(points),outcomes=rows)
    return result,totals,points


@torch.inference_mode()
def run(h,a,i,restart=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    def check(path,entry):
        if not restart and not path.exists():store(path,entry)
        assert read(path)==entry
    check(p/"settings.json",cfg)
    author,light,tiles,_=base.circuit(h,a,i,base.design(h,a,i))
    for v in base.FRESH:
        path=p/(v+".json")
        if restart or not path.exists():
            check(path,dict(config=signature(cfg),rows=expose(author,light,tiles,h,a,i,v)))
    out,_,_=audit(h,a,i,cfg)
    check(p/"result.json",out)
    if restart:
        target=p/"restart.json"
        rec=dict(anchors=signature(out["draws"]),source=digest(p/"result.json"),
                 positions=out["observations"],answers=out["answer_count"])
        if not target.exists():store(target,rec)
        assert read(target)==rec
    print(a,i,restart,[r for r in out["outcomes"] if r["event"]=="all"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=base.PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
