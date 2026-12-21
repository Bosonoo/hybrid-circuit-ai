"""Run PROVENANCE in simulation only. No OS interaction or training during a visit."""
import argparse
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marginalia_run as old
import marginaliar_release as revision
import provenance_cases as deck
import provenance_cell as cell
import provenance_grade as grade
from marginalia_run import (read,store,private,digest,rows,ask,kind,reads,LENGTH,fingerprint,
              parent,decode_batch,signature,Screen,compare)
from provenance_cases import (N,BRANCHES,DRAWS,MODES,FRESH,TRAIN,TEST,VIEWS,REPLAY,PARENTS)

FILES=("provenance_run","provenance_cell","provenance_cases","provenance_grade",
       "book_reply","longview_cell","longview_run","book_pledge")
PHASES=("practice","test","restart")


def folder(h,a,i):
    return h/("v2provenance"+a+str(i))


def design(h,a,i):
    previous=revision.settings(h,a,i)
    bare=old.design(h,a,i)
    assert previous["model"]==bare["model"]
    return dict(actor=a,seed=i,model=bare["model"],parameters=bare["count"],
         ledger=signature(bare),release=previous["release"],reader=signature(previous),
         former=previous["weight"],code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
         cases=deck.lock(),seed_data=deck.SEED,panels=list(deck.PANEL),threshold=0.,lag=cell.LAG,
         penalty=cell.RIDGE,cost=cell.COST,additional_state=cell.D,terms=cell.BASE+cell.D+1,
         revision=previous["code"],torch_version=str(torch.__version__))


def start(h,a,i,panel,writer):
    """Repeat independent openings and check them against the frozen author's receipts."""
    p=old.prior(h,a,i)
    book,proof=parent.paper(p,panel,read(p/"settings.json"))
    generated={}
    states={}
    for d in DRAWS:
        messages=[r["request"] for r in rows(panel)]
        found,state=ask(writer.reader,writer.port.mask,messages,reads(i,panel,d),
                        LENGTH[kind(panel)],None,False)
        assert found==book[str(d)]["opening"]
        assert fingerprint(state)==proof["trace"][str(d)]["opening"]
        generated[str(d)]=found
        states[d]=(state,cell.update(None,state))
    return generated,states


def before(writer,spawn,noise,cue,aside):
    state,z=spawn
    responses,state=ask(writer.reader,writer.port.mask,cue,noise,12,state)
    z=cell.update(z,state)
    diverted=None
    if aside:
        diverted,state=ask(writer.reader,writer.port.mask,[aside]*N,noise,12,state)
        z=cell.update(z,state)
    return state,z,responses,diverted


def frozen(s,z):
    return fingerprint((*s,(z,)))


def restore(p,s,z,again):
    """Only numeric circuit state crosses the independent process boundary."""
    if not again and not p.is_file():
        with p.open("xb") as f:
            torch.save((s,z),f)
    u,w=torch.load(p,weights_only=True,map_location="cpu")
    assert frozen(s,z)==frozen(u,w)
    return (u,w) if again else (s,z)


def continuation(writer,s,z,noise,question,d,screen,weights):
    initial=frozen(s,z)
    x,stage=cell.proposed(writer,s,z,question)
    stamp=fingerprint(stage[1])
    result={}
    ends={}
    committed=None
    called=[]
    take=None
    if weights is not None:
        # The main decision happens before any forced route or twin state can be consulted.
        def see(j):
            called.append(j)
            return screen.view(d,j)
        score,launch=cell.decision(writer,stage,x,weights["slow"],see)
        take=score>0.
        assert called==torch.nonzero(take).flatten().tolist()
        y,committed=decode_batch(writer,launch,writer.port.mask,noise,12,True)
        result["chosen"]=y
        ends["chosen"]=fingerprint(committed)
    for v in VIEWS:
        index={"own":d,"direct":-1,"blank":-1,"other":1-d}[v]
        seen=[]
        def observe(j):
            seen.append(j)
            return screen.view(index,j)
        permit=torch.full((N,),v!="direct",dtype=torch.bool)
        launch=writer.admit(stage,permit,observe)
        assert seen==([] if v=="direct" else list(range(N)))
        answer,end=decode_batch(writer,launch,writer.port.mask,noise,12,True)
        result[v]=answer
        ends[v]=fingerprint(end)
        if committed is not None and v in ("direct","own"):
            use=take if v=="own" else ~take
            compare(committed,end,use)
            assert all(answer[j]==y[j] for j in torch.nonzero(use).flatten().tolist())
    assert result["blank"]==result["direct"] and frozen(s,z)==initial
    assert stamp==fingerprint(stage[1])
    return dict(initial=initial,after=stamp,obs=x.tolist(),calls=called,replies=result,
                out=ends,level=score.tolist() if take is not None else [],
                page=[screen.trace[d,j]["codes"] for j in range(N)])


def records(h,a,i,panel,raw):
    p=old.prior(h,a,i)
    book,_=parent.paper(p,panel,read(p/"settings.json"))
    opened={str(d):book[str(d)]["opening"] for d in DRAWS}
    assert opened==raw["opened"]
    frames=TRAIN if panel in MODES else TEST
    out=[]
    for d in DRAWS:
        same=set()
        for frame in frames:
            for side in BRANCHES:
                tag=str(d)+"_"+frame+"_"+side
                r=raw["trials"][tag]
                _,aside,_=deck.messages(panel,frame,side)
                same.add(r["opening"])
                assert (r["aside"] is None)==(aside is None)
                assert len(r["obs"])==N and all(len(x)==cell.SIZE for x in r["obs"])
                assert set(r["replies"])==(set(VIEWS) if panel in MODES else {*VIEWS,"chosen"})
                assert r["calls"]==[k for k,x in enumerate(r["level"]) if x>0.]
                for j in range(N):
                    key=(panel,d,frame,side,j)
                    ends={name:answers[j] for name,answers in r["replies"].items()}
                    q=deck.evaluate(panel,j,opened,d,side,r["ack"][j],
                               None if aside is None else r["aside"][j],ends)
                    vote=None
                    if panel in FRESH:
                        vote=r["level"][j]
                        assert ends["chosen"]==ends["own" if vote>0 else "direct"]
                    out.append((key,r["obs"][j],dict(**q,trace=r["initial"],signal=signature(r["obs"][j]),
                           light=r["page"][j],after=r["after"],proof=signature(ends),actual=vote)))
        assert len(same)==1
    assert len(raw["trials"])==len(frames)*4 and len(raw["views"])==3*N
    return out


def retrieve(h,a,i,panel,root,meta,get=read):
    p=root/(panel+".json")
    r=get(p)
    assert r["panel"]==panel and r["settings"]==signature(meta)
    assert r["fit"]==(None if panel in MODES else digest(root/"fit.json"))
    fn=p.with_suffix(".private")
    assert digest(fn)==r["raw"]
    raw=read(fn)
    content=records(h,a,i,panel,raw)
    assert signature(content)==r["items"]
    paths={t:digest(root/t) for t in r["saved"]}
    assert paths==r["saved"]
    return content


def execute(h,a,i,panel,root,meta,parts,weights,again):
    p=root/(panel+".json")
    if not again and p.is_file():
        return retrieve(h,a,i,panel,root,meta)
    writer,light,tiles,_=parts
    t=time.monotonic()
    opened,states=start(h,a,i,panel,writer)
    screen=Screen(light,tiles,{k:{"opening":v} for k,v in opened.items()})
    data=p.with_suffix(".private")
    if again:
        recorded=read(data)
        assert opened==recorded["opened"] and read(p)["raw"]==digest(data)
    visits={}
    saved={}
    for d in DRAWS:
        draw=reads(i,panel,d)
        stamp=frozen(*states[d])
        for frame in (TRAIN if panel in MODES else TEST):
            restore_point=(panel,d,frame) in REPLAY
            if again and not restore_point:
                continue
            for side in BRANCHES:
                tag=str(d)+"_"+frame+"_"+side
                cue,aside,q=deck.messages(panel,frame,side)
                state,z,ack,extra=before(writer,states[d],draw,cue,aside)
                if restore_point:
                    f=panel+"_"+tag+".pt"
                    state,z=restore(root/f,state,z,again)
                    saved[f]=digest(root/f)
                outcome=continuation(writer,state,z,draw,q,d,screen,weights)
                trace=dict(opening=stamp,ack=ack,aside=extra,**outcome)
                assert frozen(*states[d])==stamp
                if again:
                    assert trace==recorded["trials"][tag]
                visits[tag]=trace
    if again:
        assert read(p)["saved"]==saved
        return len(visits)*N
    raw=dict(opened=opened,trials=visits,views=list(screen.trace.values()))
    content=records(h,a,i,panel,raw)
    private(data,raw)
    result=dict(settings=signature(meta),panel=panel,raw=digest(data),saved=saved,
                items=signature(content),seconds=time.monotonic()-t,
                fit=None if weights is None else digest(root/"fit.json"))
    store(p,result)
    assert content==retrieve(h,a,i,panel,root,meta)
    return content


def training(root,batches,i):
    assert len(batches)==len(MODES)*len(DRAWS)*N*len(TRAIN)*len(BRANCHES)
    keys,observations,labels=zip(*batches,strict=True)
    x=torch.tensor(observations,dtype=torch.float64)
    y=torch.tensor([r["advantage"] for r in labels],dtype=torch.float64)
    r=cell.fit(keys,x,y,i)
    return dict(settings=digest(root/"settings.json"),m=len(keys),panels=[digest(root/(p+".json")) for p in MODES],
                receipt=signature(batches),positive=int((y>0.).sum()),negative=int((y<0.).sum()),**r)


def verification(h,a,i,root,get=read):
    meta=get(root/"settings.json")
    assert meta==design(h,a,i)
    practice=sum([retrieve(h,a,i,panel,root,meta,get) for panel in MODES],[])
    fitted=get(root/"fit.json")
    assert fitted==training(root,practice,i)
    held=sum([retrieve(h,a,i,panel,root,meta,get) for panel in FRESH],[])
    former=read(old.folder(h,a,i)/"fit.json")["weights"]["learned"]
    proof,decision=grade.grade(held,fitted["weights"],former)
    return (dict(settings=digest(root/"settings.json"),fit=digest(root/"fit.json"),
               panels=[digest(root/(v+".json")) for v in FRESH],score=signature(proof),
               decision=decision,entries=len(held)),proof,practice)


def replay(root):
    return dict(confirmed=N*len(REPLAY)*2,panels=[list(k) for k in REPLAY],
                source=digest(root/"result.json"))


@torch.inference_mode()
def run(h,a,i,phase):
    cfg=design(h,a,i)
    root=folder(h,a,i)
    root.mkdir(exist_ok=True)
    if phase=="practice" and not (root/"settings.json").exists():
        store(root/"settings.json",cfg)
    assert cfg==read(root/"settings.json")
    writer,light,tiles,counts=old.circuit(h,a,i,old.design(h,a,i))
    writer.field=revision.Release(writer.field)
    parts=writer,light,tiles,counts
    if phase=="practice":
        observations=[]
        for panel in MODES:
            observations.extend(execute(h,a,i,panel,root,cfg,parts,None,False))
            print(a,i,panel,len(observations),flush=True)
        data=training(root,observations,i)
        if not (root/"fit.json").is_file():
            store(root/"fit.json",data)
        assert data==read(root/"fit.json")
        print("frozen",a,i,data["positive"],data["negative"],digest(root/"fit.json"),flush=True)
        return
    fit=read(root/"fit.json")
    assert fit["settings"]==digest(root/"settings.json")
    assert fit["panels"]==[digest(root/(p+".json")) for p in MODES]
    restored=0
    for panel in FRESH:
        batch=execute(h,a,i,panel,root,cfg,parts,fit["weights"],phase=="restart")
        if phase=="restart":
            restored+=batch
        print(a,i,panel,phase,flush=True)
    result,_,_=verification(h,a,i,root)
    path=root/"result.json"
    if phase=="test" and not path.exists():
        store(path,result)
    assert read(path)==result
    if phase=="restart":
        assert restored==replay(root)["confirmed"]
        path=root/"restart.json"
        if not path.exists():
            store(path,replay(root))
        assert read(path)==replay(root)
    print(a,i,phase,result["decision"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("phase",choices=PHASES)
    run(**vars(cli.parse_args()))
