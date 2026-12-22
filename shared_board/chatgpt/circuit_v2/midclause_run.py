"""MIDCLAUSE. Re-sample the exact original SCRIPTORIUM paths and keep causal forecasts."""
from pathlib import Path
import argparse
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import time
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midclause_cell as c
import motif_run as parent
from motif_run import old,run as g,m,digest,take,H,PARENTS,origin,signature,put,checksum
from book_reply import where

FILES=("midclause_run","midclause_cell","motif_run","motif_cell","scriptorium_run",
       "scriptorium_engine","midstream_run","book_reply","hinge_home")


def folder(a,i):
    return H/("v2midclause"+a+str(i))


def spec(a,i):
    root=origin(a,i)
    base=parent.folder(a,i)
    cfg=parent.spec(a,i)
    assert cfg==take(base/"settings.json")
    assert take(base/"restart.json")==parent.repeat(base,take(base/"result.json"))
    return dict(actor=a,seed=i,source=signature(cfg),replay=digest(base/"restart.json"),
       settings=digest(root/"settings.json"),body=cfg["body"],panels=list(m.HELD),
       rare=c.RARE,peak=c.PEAK,shift=c.SHIFT,cut=c.CUT,arms=list(c.ARMS),temp=g.TEMP,
       alphabet=take(root/"settings.json")["alphabet"],software=str(torch.__version__),numpy=str(np.__version__),
       scripts={n:digest(Path(__file__).with_name(n+".py")) for n in FILES})


def trace(ids,text,decode):
    """Assign word starts to the actual pre-piece clocks. Never retokenise the story."""
    pieces=[decode([k]) for k in ids]
    assert ''.join(pieces)==text
    indices=[j for j,v in enumerate(pieces) for _ in v]
    hits=list(m.WORD.finditer(text))
    rows=[]
    for index,match in enumerate(hits,1):
        if m.TITLE.fullmatch(match.group()):
            t=indices[match.start()]
            assert c.PREFIX.match(pieces[t])[1]==match.group()[0]
            rows.append((index,t,c.channel(match.group())))
    return rows


def arrange(r,book,v,z,n,twin,j):
    story=book["story"]
    observed={k:(t,w) for k,t,w in trace(story["ids"],story["text"],r.decode)}
    times=np.array([observed[k][0] for k in z["positions"]],dtype=int)
    capitals=np.array([observed[k][1] for k in z["positions"]],dtype=int)
    marker=-1
    phrase=m.NEW[j%4]
    if z["eligible"]:
        idx=z["point"]
        assert n and twin and n!=twin and capitals[idx]==c.channel(n)
        marker=int(times[idx])
        w=r.decode([story["ids"][marker]])
        if w.startswith(" "):
            phrase=" "+phrase
    extra=r.tokens(phrase)
    gaps=trace(extra,phrase,r.decode)
    assert len(gaps)==len(z.get("intermediate",gaps))
    return dict(t=times,letters=capitals,alternate=c.channel(twin) if marker>=0 else -1,
                point=marker,extra=extra,starts=np.array([a[2] for a in gaps],dtype=int),
                mid=[a[1] for a in gaps])


def draw(r,mask,wire,i,v,d,first,books,rec,cases):
    opening,s=first[d]
    assert g.fingerprint(s)==rec["prefix"] if s is not None else rec["prefix"]=="empty"
    if opening is not None:
        assert opening==[b["opening"] for b in books]
    before=r.advance([([0] if s is None else [])+[1,*r.tokens(t),3,2] for t in g.prompts(v)],s)
    scores,state=before
    live=torch.ones(g.N,dtype=torch.bool)
    assert g.key((scores,state,live))==rec["first"]
    logs=[]
    records=[]
    # This copy is examiner-only. Its rows are never passed back into the main story.
    saved=state
    when=torch.tensor([u["point"] for u in cases])
    for t,u in enumerate(g.rolls(i,v,d)):
        if not live.any():
            break
        p=(scores.float().masked_fill(~mask,-torch.inf).double()/g.TEMP).softmax(-1)
        records.append(c.projection(p,wire))
        if (t==when).any():
            assert live[t==when].all()
            saved=where(t==when,state,saved)
        ids=(p.cumsum(-1)<=u[:,None]).long().sum(-1)
        assert mask[ids].all()
        bad=~mask[scores.argmax(-1)]
        logs.append(torch.stack((torch.where(live,ids,-1),bad.long()*live),1))
        logits,candidate=r.net(ids[:,None],state)
        state=where(live,candidate,state)
        scores=logits[:,0]
        live=live & ids.ne(3)
    assert g.key((scores,state,live))==rec["state"]
    assert g.decode(r,torch.stack(logs))==[b["story"] for b in books]
    prior=torch.stack(records).numpy()
    # Legitimate introducer from the same state, recomputing the forecast at its end.
    # Feed no rival letters, even for the longer introductions.
    oldkey=g.fingerprint(saved)
    seq=[]
    post=prior[np.maximum(when.numpy(),0),np.arange(g.N)].copy()
    branch=saved
    for pos in range(max(len(u["extra"]) for u in cases)):
        seq.append(post.copy())
        x=torch.tensor([u["extra"][pos] if pos<len(u["extra"]) else 0 for u in cases])
        logits,candidate=r.net(x[:,None],branch)
        branch=where(x!=0,candidate,branch)
        p=(logits[:,0].float().masked_fill(~mask,-torch.inf).double()/g.TEMP).softmax(-1)
        post=np.where(x.numpy()[:,None]!=0,c.projection(p,wire).numpy(),post)
    assert g.fingerprint(saved)==oldkey and g.key((scores,state,live))==rec["state"]
    return prior,post,np.stack(seq)


def panel(r,mask,wire,a,i,v):
    p=origin(a,i)
    verified=parent.panel(m.rc.alphabet(),p,r.codec,v)
    docs,_,record=old.verify(p,v,take)
    names=[[old.named(v,t,b) for t,b in zip(old.cases(v),draws,strict=True)] for draws in docs]
    first=g.prefix(r,mask,i,v)
    traces=[]
    rows=[]
    for d,books in enumerate(docs):
        z=verified[d*g.N:(d+1)*g.N]
        plan=[arrange(r,book,v,z[j][1],names[d][j],names[1-d][j],j) for j,book in enumerate(books)]
        rec=record["replay"][d]
        assert rec["draw"]==d
        raw,post,path=draw(r,mask,wire,i,v,d,first,books,rec,plan)
        traces.append(dict(draw=d,samples=len(raw),story=rec["state"],projected=checksum(raw),
             extra=checksum(path),introduced=checksum(post)))
        for j,(info,x) in enumerate(z):
            u=plan[j]
            seq=raw[u["t"],j]
            intr=path[u["mid"],j]
            for arm in c.ARMS:
                y=c.count(arm,x,u["letters"],seq,u["alternate"],post[j],intr,u["starts"])
                rows.append(dict(arm=arm,**info,**y))
        print(v,d,len(raw),flush=True)
    return dict(rows=rows,draws=traces)


def combine(p,s,read=take):
    allrows=[r for v in m.HELD for r in read(p/(v+".json"))["rows"]]
    assert len(allrows)==4*g.N*len(c.ARMS)
    out=c.summary(allrows)
    baseline=read(parent.folder(s["actor"],s["seed"])/"result.json")["held"]["summary"]["fixed"]
    for oldkey,newkey in (("valid","valid"),("words","words"),("opportunities","candidates"),
                         ("unscheduled","alarm"),("timed","hit"),("noticed","noticed"),
                         ("donor","donor"),("insert_first","insert_first")):
        assert out["fixed"][newkey]==baseline[oldkey]
    return dict(settings=signature(s),sources={v:signature(read(p/(v+".json"))) for v in m.HELD},
                trials=signature(allrows),summary=out,qualified=c.gate(out))


@torch.inference_mode()
def main(a,i,restart,attempt):
    assert sys.flags.isolated and not sys.flags.optimize
    cfg=spec(a,i)
    p=folder(a,i)
    p.mkdir(exist_ok=True)
    stage=p/(("again" if restart else "main")+str(attempt))
    stage.mkdir(exist_ok=False)
    now=time.monotonic()
    watch=g.Monitor(stage,"test")
    g.store(stage/"begin.json",dict(arm=a,seed=i,again=int(restart),attempt=attempt,lock=signature(cfg)))
    try:
        watch(0,True)
        r,mask,meta=g.load(H,a,i,"open","graph",watch)
        assert meta==take(origin(a,i)/"settings.json")
        wire=c.wiring(r.decode)
        cfg["wiring"]=signature(wire.tolist())
        put(p/"settings.json",cfg,restart)
        for v in m.HELD:
            if restart or not (p/(v+".json")).exists():
                report=panel(r,mask,wire,a,i,v)
                put(p/(v+".json"),report,restart)
        out=combine(p,cfg)
        put(p/"result.json",out,restart)
        watch(r.net.calls+1,True)
        done=dict(seconds=time.monotonic()-now,ticks=r.net.calls,
              begin=digest(stage/"begin.json"),samples=digest(stage/"samples.jsonl"),
              result=digest(p/"result.json"),settings=digest(p/"settings.json"))
        g.store(stage/"completed.json",done)
        if restart:
            put(p/"restart.json",dict(result=done["result"],settings=done["settings"],
                     trials=out["trials"],panels=out["sources"],ticks=r.net.calls))
        print(a,i,out["qualified"],[(k,v["hit"],v["alarm"]) for k,v in out["summary"].items()])
    except BaseException as e:
        if not (stage/"completed.json").exists():
            g.store(stage/"stopped.json",dict(seconds=time.monotonic()-now,reason=type(e).__name__))
        raise


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("a",choices=PARENTS)
    ap.add_argument("i",type=int,choices=(1,2,3))
    ap.add_argument("--restart",action="store_true")
    ap.add_argument("--attempt",type=int,default=1)
    main(**vars(ap.parse_args()))
