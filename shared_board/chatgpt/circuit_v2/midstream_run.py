"""MIDSTREAM. Execute unaltered writers. Check a genuine within-message restart."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import autograph_play as old
from autograph_play import (read,digest,store,private,fingerprint,PARENTS,N,rows,DRAWS,
                            ask,reads,kind,LENGTH,signature)
from book_reply import where
from midstream_cases import (seal,PANELS,SALT,STEP,NEXT,TEMP,LIMIT,QUESTIONS,prompts,audit)

BODY="independent"
SOURCE="begin"
FILES=("midstream_run","midstream_cases","autograph_play","autograph_cases","selfname_cases",
       "book_reply","refrain_run","longview_run","foldback_run","autograph_fit")


def folder(h,a,i):
    return h/("v2midstream"+a+str(i))


def randoms(i,panel,d):
    seed=SALT+i*7887+PANELS.index(panel)*167
    z=torch.rand((LIMIT,N),dtype=torch.float64,generator=torch.Generator().manual_seed(seed))
    if panel=="fresh" and d:
        z[:64]=torch.rand((64,N),dtype=torch.float64,generator=torch.Generator().manual_seed(seed+35563))
    return z


def settings(h,a,i):
    parent=old.folder(h,a,i,BODY)
    prev=read(parent/"settings.json")
    assert prev["version"]==BODY and prev["arm"]==a and prev["seed"]==i
    return dict(actor=a,seed=i,version=BODY,model=prev["loaded"],count=prev["count"],
        alphabet=prev["alphabet"],parent=digest(parent/"settings.json"),source=digest(parent/"begin.json"),
        seal=seal(),limit=LIMIT,temp=TEMP,step=STEP,advance=NEXT,software=str(torch.__version__),
        randoms={k+str(d):sha256(randoms(i,k,d).numpy().tobytes()).hexdigest() for k in PANELS for d in DRAWS},
        code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def restore(h,a,i):
    reader,port,info=old.inherited(h,a,i,BODY)
    p=old.folder(h,a,i,BODY)
    prev=old.settings(h,a,i,BODY,info)
    assert prev==read(p/"settings.json")
    return reader,port.mask,old.paper(p,SOURCE,prev)


def begin(actor,i,panel,d):
    reader,mask,(known,history)=actor
    opening=None
    s=None
    if panel=="carry":
        opening,s=ask(reader,mask,[r["request"] for r in rows(SOURCE)],reads(i,SOURCE,d),
                      LENGTH[kind(SOURCE)],None,False)
        assert opening==known[str(d)]["opening"]
        assert fingerprint(s)==history["trace"][str(d)]["opening"]
    text=prompts(panel)
    y,state=reader.advance([([0] if s is None else [])+[1,*reader.tokens(t),3,2] for t in text],s)
    return opening,(y,state,torch.ones(N,dtype=torch.bool))


def key(snap):
    y,s,live=snap
    return fingerprint(((y,live),*s))


def segment(reader,mask,snap,random):
    """Ordinary REFRAIN decoder with a carryable logits and live mask. -1 never feeds back."""
    scores,state,live=snap
    choices=[]
    for u in random:
        if not live.any():
            break
        v=scores.float().masked_fill(~mask,-torch.inf)
        p=(v.double()/TEMP).softmax(-1).cumsum(-1)
        ids=(p<=u[:,None]).long().sum(-1)
        assert mask[ids].all()
        bad=~mask[scores.argmax(-1)]
        choices.append(torch.stack((torch.where(live,ids,-1),bad.long()*live),1))
        next_logits,follower=reader.net(ids[:,None],state)
        scores=next_logits[:,0]
        state=where(live,follower,state)
        live=live & ids.ne(3)
    log=torch.stack(choices) if choices else torch.empty(0,N,2,dtype=torch.long)
    return log,(scores,state,live)


def decode(reader,log):
    out=[]
    for z in log.transpose(0,1):
        ids=z[:,0].tolist()
        if -1 in ids:
            k=ids.index(-1)
            assert all(v==-1 for v in ids[k:])
            ids=ids[:k]
        done=bool(ids and ids[-1]==3)
        if done:
            ids.pop()
        assert all(j>=8 for j in ids)
        out.append(dict(ids=ids,text=reader.decode(ids),reason="end" if done else "limit",
                        blocked=int(z[:,1].sum())))
    return out


def saved(root,panel,d):
    return root/(panel+str(d)+".state")


def checkpoint(f,snap):
    if not f.exists():
        # Only recurrent tensors, current next-piece voltages and an activity mask.
        with f.open("xb") as dst:
            torch.save(snap,dst)
    back=torch.load(f,map_location="cpu",weights_only=True)
    assert key(back)==key(snap)


def witness(start,log,stop):
    return dict(start=key(start),active=int(start[-1].sum()),next=signature(log.tolist()),
                ticks=len(log),eligible=int(log[:,:,0].ne(-1).sum()),end=key(stop))


def aftermath(reader,mask,signals,state):
    before=fingerprint(state)
    replies={q:ask(reader,mask,[msg]*N,signals,12,state)[0] for q,msg in QUESTIONS.items()}
    assert before==fingerprint(state)
    return replies


def draw(actor,i,panel,d,root):
    reader,mask,_=actor
    start,snap=begin(actor,i,panel,d)
    seed=randoms(i,panel,d)
    prefix,x=segment(reader,mask,snap,seed[:STEP])
    check,copy=old.decode_batch(reader,snap[:2],mask,seed,STEP,False)
    assert check==decode(reader,prefix) and fingerprint(copy)==fingerprint(x[1])
    path=saved(root,panel,d)
    checkpoint(path,x)
    mid,y=segment(reader,mask,x,seed[STEP:STEP+NEXT])
    verify=witness(x,mid,y)
    tail,z=segment(reader,mask,y,seed[STEP+NEXT:])
    result=decode(reader,torch.cat((prefix,mid,tail),0))
    turns=aftermath(reader,mask,seed,z[1])
    books=[]
    for j,r in enumerate(result):
        book=dict(story=r,**{k:v[j] for k,v in turns.items()})
        if start is not None:
            book["opening"]=start[j]
        assert bool(z[-1][j])==(r["reason"]=="limit")
        books.append(book)
    return books,dict(snapshot=digest(path),witness=verify,state=key(z),draw=d)


def check(actor,p,i,panel,entry):
    reader,mask,_=actor
    d=entry["draw"]
    path=saved(p,panel,d)
    assert digest(path)==entry["snapshot"]
    x=torch.load(path,map_location="cpu",weights_only=True)
    mid,y=segment(reader,mask,x,randoms(i,panel,d)[STEP:STEP+NEXT])
    assert witness(x,mid,y)==entry["witness"]
    return signature(entry["witness"])


def receipt(path,report):
    return dict(source=digest(path),matches=[signature(x["witness"]) for x in report["replay"]])


def verified(p,panel,take=read):
    doc=take(p/(panel+".json"))
    raw=p/(panel+".private")
    assert doc["proof"]==digest(raw) and doc["configuration"]==digest(p/"settings.json")
    books=read(raw)
    items,score=audit(panel,books)
    assert doc["score"]==score and doc["items"]==signature(items)
    assert doc["panel"]==panel and [x["draw"] for x in doc["replay"]]==list(DRAWS)
    for x in doc["replay"]:
        assert digest(saved(p,panel,x["draw"]))==x["snapshot"]
    return books,items,doc


@torch.inference_mode()
def run(h,a,i,panel,restart=False):
    cfg=settings(h,a,i)
    root=folder(h,a,i)
    p=root/(panel+".json")
    root.mkdir(exist_ok=True)
    s=root/"settings.json"
    if not s.exists():
        assert not restart and panel=="carry"
        store(s,cfg)
    assert cfg==read(s)
    actor=restore(h,a,i)
    if not p.exists():
        assert not restart
        t=time.monotonic()
        books=[]
        replay=[]
        for d in DRAWS:
            b,record=draw(actor,i,panel,d,root)
            books.append(b)
            replay.append(record)
            print(a,i,panel,d,max(len(q["story"]["ids"]) for q in b),flush=True)
        raw=p.with_suffix(".private")
        private(raw,books)
        items,score=audit(panel,books)
        doc=dict(panel=panel,configuration=digest(s),proof=digest(raw),seconds=time.monotonic()-t,
                 items=signature(items),score=score,replay=replay)
        store(p,doc)
    _,_,doc=verified(root,panel)
    if restart:
        checks=[check(actor,root,i,panel,r) for r in doc["replay"]]
        record=receipt(p,doc)
        assert record["matches"]==checks
        out=root/(panel+"_restart.json")
        if not out.exists():
            store(out,record)
        assert read(out)==record
    print(a,i,panel,restart,doc["score"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("panel",choices=PANELS)
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
