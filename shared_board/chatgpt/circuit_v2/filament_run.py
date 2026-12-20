"""Reproduce post-course ROLLCALL and transplant only selected surviving deposits.

All labelled boundaries, guided prefixes and alternate answers are diagnostic.
They cannot influence ordinary generation. Only numeric measurements leave
the local root. Never start a rental or connect to a desktop.
"""
from pathlib import Path
from contextlib import nullcontext
from hashlib import sha256
import json
import argparse
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

import rollcall_run as rc
from rollcall_run import (TRIALS,KEYS,CAP,QUESTIONS,FILLER,prepared,inputs,arm_banks,
    digest,signature,store,contacts,replay_pair,decode_batch,header,TOL,DECKS)
from book_train import atomic
from refrain_cases import simple
from filament_trace import observer,read,modify,regions,EPS,err

TIMES=("now","user")
ARMS=("keep","remove","exchange","nearby","restore")


def conditions(bank):
    return ARMS if bank else ARMS[:1]


def files():
    return {**rc.source(),**{name:digest(Path(__file__).with_name(name+".py")) for name in
            ("filament_run","filament_trace","book_reply","book_scan","refrain_cases")}}


def load(root,arm,i):
    p=root/("v2rollcallafter"+arm+str(i))
    cfg=json.loads((p/"result.json").read_bytes())
    raw=(p/"rows.private").read_bytes()
    pool=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    assert pool["header"]==header(root) and signature(pool["pool"])==pool["items"]
    assert cfg["private"]==sha256(raw).hexdigest()
    setup=cfg["settings"]
    assert setup["arm"]==arm and setup["seed"]==i and setup["phase"]=="after"
    assert setup["settings"]==signature(pool) and setup["code"]==rc.source()
    r,port,proof=prepared(root,arm[4:]+str(i),arm[:4])
    assert proof==setup["proof"]
    return r,port,proof,pool["pool"],json.loads(raw),cfg


def settings(ref,arm,i):
    return dict(arm=arm,seed=i,files=files(),proof=ref["settings"]["proof"],
         earlier=ref["private"],pool=ref["settings"]["settings"],banks=arm_banks(arm),
         eps=EPS,tol=TOL,cap=CAP,engine=str(torch.__version__),trials=list(conditions(arm_banks(arm))))


def batches(target,reader,answer,expected):
    symbols=reader.tokens(expected)+[3]
    made=answer["ids"]+([3] if answer["reason"]=="end" else [])
    assert reader.decode(answer["ids"])==answer["text"]
    assert 1<=len(symbols)<=CAP and (answer["reason"]=="end" or len(made)==CAP)
    pos=next((j for j,(x,y) in enumerate(zip(symbols,made)) if x!=y),len(symbols)-1)
    valid=answer["reason"]=="end"
    same=simple(answer["text"])
    return dict(stop=int(valid),contacts=int(symbols==made),
                correct=int(valid and same==simple(expected)),
                other=int(valid and same==simple(target)),
                literal=int(valid and answer["text"]==expected),
                at=pos,limit=int(not valid),width=len(symbols)-1)


def write_private(p,record):
    data=json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if p.is_file():
        assert p.read_bytes()==data
    else:
        atomic(p,lambda f:f.write_bytes(data))
    return sha256(data).hexdigest()


def save_arrays(p,arrays):
    def put(f):
        with f.open("xb") as buf:
            np.savez_compressed(buf,**arrays)
    if not p.is_file():
        atomic(p,put)
    with np.load(p,allow_pickle=False) as pack:
        assert set(arrays)==set(pack.files)
        assert all(np.array_equal(x,pack[k]) for k,x in arrays.items())
    return digest(p)


def remember(prefix,parts,arrays,precision):
    for i,a in enumerate(parts):
        name=prefix+"_"+str(i)
        for fld in ("h","b","value","q","tokens","initial","last","raw"):
            arrays[name+"_"+fld]=a[fld].numpy()
        for fld in ("matrix_error","echo_error"):
            precision[fld]=max(precision.get(fld,0.),a[fld])


def read_at(parts,target,precision,limit=None):
    m,vals,test=read(parts,target,limit)
    for k,x in test.items():
        precision[k]=max(precision.get(k,0.),x)
    return m,[{k:v[j].item() for k,v in vals.items()} for j in range(len(target))]


def ask_free(reader,mask,pre,q,watch=False):
    with (observer(reader.net) if watch else nullcontext([])) as seen:
        head,state=contacts(reader,q,pre)
        guessed,_=decode_batch(reader,(head,state),mask,None,CAP,True)
    return guessed,seen,head,state


def measured(reader,mask,out,truth,clipped,old=None):
    answers,_,head,state=out
    scores,_=replay_pair(reader,head,state,truth,mask)
    records=[]
    for j,(g,s) in enumerate(zip(answers,scores,strict=True)):
        delta=0.
        if old is not None:
            assert g==old[j]["greedy"],j
            delta=max(abs(x-y) for x,y in zip(s,old[j]["likelihood"],strict=True))
            assert delta<=TOL,(j,delta)
        evidence=batches(truth[j^1],reader,g,truth[j])
        records.append(dict(**evidence,logp=s[0],foil=s[1],margin=s[0]-s[1],
                            clipped=clipped[j],difference=delta))
    return records


def plan(state,offset,m,trivial,prior):
    alt={"keep":(state,[0]*len(m))}
    for kind,a,b in (("remove",m,torch.zeros_like(m)),("exchange",m,m[torch.arange(len(m))^1]),
                     ("nearby",trivial,torch.zeros_like(trivial)),("restore",m,prior)):
        alt[kind]=modify(state,offset,a,b)
    return alt


def group(p,r,port,arm,doc,old,deck,k,setup):
    batch=inputs(doc,deck,k)
    n=arm_banks(arm)
    stamp=p/(deck+"_"+k+".json")
    if stamp.is_file():
        receipt=json.loads(stamp.read_bytes())
        assert receipt["settings"]==setup
        assert digest(stamp.with_suffix(".private"))==receipt["proof"]
        if n:
            assert digest(stamp.with_suffix(".npz"))==receipt["arrays"]
        return digest(stamp)
    begin=time.monotonic()
    trace,precision,log,private={}, {}, {}, {}
    facts=[[0,1,*r.tokens(a["text"]),3] for a in batch]
    with (observer(r.net) if n else nullcontext([])) as opening:
        _,s=r.advance(facts)
        _,u=contacts(r,[1,*r.tokens(FILLER),3],s)
    # No prefix is teacher-forced at this stage.
    for timing,x in (("now",s),("user",u)):
        path=opening[:1 if timing=="now" else 2]
        for j,text in enumerate(QUESTIONS[KEYS.index(k)]):
            key=deck+"_"+k+str(j)+"_"+timing
            query=[1,*r.tokens(text),3,2]
            baseline=ask_free(r,port.mask,x,query,n>0)
            truth=[v["expected"] for v in batch]
            ordinary=measured(r,port.mask,baseline,truth,[0]*12,old[key])
            data={"keep":ordinary}
            private[key]={"keep":baseline[0]}
            live={}
            if n:
                w,control=regions(r,batch,opening[0]["tokens"])
                if not trace:
                    remember("story",opening,trace,precision)
                    trace["target"]=w.numpy()
                    trace["other"]=control.numpy()
                    with observer(r.net) as resets:
                        _,restored=r.net(opening[0]["tokens"],u)
                    assert u[-n][0].count_nonzero()>0
                    assert torch.equal(s[-n][0],restored[-n][0])
                    assert resets[0]["h"][:,0].count_nonzero()==0
                    _,zero=read_at(resets,w,precision)
                    assert all(r0["initial"]==0 for r0 in zero)
                    remember("reset",resets,trace,precision)
                m,live["available"]=read_at(path,w,precision)
                other,_=read_at(path,control,precision)
                first,live["original"]=read_at(opening[:1],w,precision)
                follow=baseline[1]
                remember(key,follow,trace,precision)
                joined=path+follow[:1]
                _,live["asked"]=read_at(joined,w,precision)
                # Re-check a nonzero initial bank separately at the prompt boundary.
                init=follow[0]["tokens"]>=8
                _,qonly=read_at(follow[:1],init,precision)
                target=torch.tensor([z["at"] for z in ordinary])+sum(a["h"].size(1) for a in joined)
                _,live["decision"]=read_at(path+follow,w,precision,target)
                for a,b in zip(live["asked"],qonly,strict=True):
                    a["pre_question_echo"]=b["initial"]
                trace[key+"_decision"]=target.numpy()
                alternatives=plan(x,n,m,other,first)
                for label in ARMS[1:]:
                    pre,clips=alternatives[label]
                    out=ask_free(r,port.mask,pre,query)
                    data[label]=measured(r,port.mask,out,truth,clips)
                    private[key][label]=out[0]
                if timing=="now":
                    assert data["restore"]==[{**a,"difference":0.} for a in ordinary]
                    assert private[key]["restore"]==baseline[0]
            log[key]=dict(effects=data,activity=live)
    private_id=write_private(stamp.with_suffix(".private"),private)
    vectors=save_arrays(stamp.with_suffix(".npz"),trace) if n else ""
    store(stamp,dict(settings=setup,proof=private_id,arrays=vectors,errors=precision,
                     rows=log,seconds=time.monotonic()-begin))
    return digest(stamp)


@torch.inference_mode()
def run(root,arm,i):
    actor,port,proof,pool,previous,ref=load(root,arm,i)
    base=root/("v2filament"+arm+str(i))
    base.mkdir(exist_ok=True)
    cfg=settings(ref,arm,i)
    setting=base/"settings.json"
    if setting.exists():
        assert json.loads(setting.read_bytes())==cfg
    else:
        store(setting,cfg)
    parts={}
    for deck in DECKS:
        for k in KEYS:
            stem=deck+"_"+k
            parts[stem]=group(base,actor,port,arm,pool,previous,deck,k,signature(cfg))
            print("FILAMENT",arm,i,stem,parts[stem],flush=True)
    total=dict(settings=signature(cfg),groups=parts)
    final=base/"result.json"
    if final.exists():
        assert json.loads(final.read_bytes())==total
    else:
        store(final,total)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=TRIALS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    run(args.root,args.arm,args.seed)
