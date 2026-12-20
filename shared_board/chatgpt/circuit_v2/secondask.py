"""SECONDASK. Diagnostic forks at the end of a real generated draft.

Only the examiner sees the old reply records. Reconstruct the state by
replaying the same emitted pieces and compare ordinary continuations
before doing controlled interventions. This is a laboratory analysis.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_reply import where
from book_train import store,digest
from galley_run import replay,state_distance
from spindle_run import filekey,noises,turn,code,fitted,MODES,FAMILIES
from spindle_load import prepared
from spindle_cases import NAME,JOB,QUESTION,IDEAS,works,single,lock,CAP

PROMPTS={"full":{"obj":QUESTION,"job":JOB,"name":NAME},
         "brief":{"obj":"Which object?","job":"Which job?","name":"Which name?"}}
ORDER=(("obj","job","name"),("job","obj","name"))


def live_sources():
    return {**code(),**{t:digest(Path(__file__).with_name(t+".py")) for t in
                         ("secondask","book_glint","book_rivet","refrain_cell","spindle_load")}}


def archive(root,f,i,m,phase,mode):
    d=root/filekey(f,i,m,phase)
    cfg=d/"settings.json"
    info=d/(mode+".json")
    receipt=json.loads(info.read_bytes())
    path=d/(mode+".private")
    assert digest(cfg)==receipt["config"] and digest(path)==receipt["sha256"]
    out=json.loads(path.read_bytes())
    assert len(out)==12 and all("draft" in t for t in out)
    return out,dict(panel=digest(info),responses=digest(path),settings=digest(cfg)),json.loads(cfg.read_bytes())


def emitted(answers):
    seq=[]
    for x in answers:
        d=x["draft"]
        assert d["reason"] in ("limit","end") and all(8<=v<4096 for v in d["ids"])
        seq.append(d["ids"]+([3] if d["reason"]=="end" else []))
    return seq


def advance(net,start,seq,fast):
    """Replay active tokens only. Every finished stream is held."""
    lengths=torch.tensor(list(map(len,seq)))
    assert len(seq) and lengths.min()>0
    state=start
    # Batching may change floating-point summation. Always test both
    # subsequent free replies. The slow branch repeats the original shapes.
    pos=0
    for right in sorted(set(lengths.tolist())):
        while pos<right:
            n=min(right-pos,128 if fast else 1)
            active=lengths>pos
            inp=torch.tensor([s[pos:pos+n] if a else [3]*n for s,a in zip(seq,active,strict=True)])
            if fast and hasattr(net,"sense"):
                _,z=net.sense(inp,state)
            else:
                _,z=net(inp,state)
            state=where(active,z,state)
            pos+=n
    return state


def series(reader,mask,rng,orders,words,state):
    result=[]
    x=state
    for slot in orders:
        out,x=turn(reader,mask,[PROMPTS[words][slot]]*12,rng,x)
        result.append((out,x))
    return result


def recreate(reader,mask,rng,init,actual):
    src=emitted(actual)
    errors=[]
    for fast in (True,False):
        state=advance(reader.net,init,src,fast)
        replies=series(reader,mask,rng,ORDER[0][:2],"full",state)
        errors.append(sum(x!=b[role] for role,(out,_) in zip(("item","job"),replies,strict=True)
                          for x,b in zip(out,actual,strict=True)))
        if not errors[-1]:
            return state,errors
    return None,errors


def intervention(s,cond):
    if cond!="empty":
        return s
    # Only the extra rolling rows, not the previous contact or RIVET.
    panel,last=s[-1]
    return s[:-1]+((torch.zeros_like(panel),last),)


def no_rows(tokens,listener):
    return torch.zeros_like(tokens,dtype=torch.bool)


def survival(base,x,net,counts,extra,cond):
    """Count rows inherited from the original request. Verify actual tensors."""
    if not extra:
        return [-1]*len(counts)
    original=base[-1][0].view(len(counts),net.slots,-1)
    current=x[-1][0].view(len(counts),net.slots,-1)
    # The 32 rows are left-padded. Earlier rows shift towards the left.
    old=original.ne(0).any(-1)
    remain=[]
    for a,b,mask,n in zip(original,current,old,counts,strict=True):
        n=0 if cond=="hold" else min(net.slots,n)
        if cond=="empty":
            assert not b[:net.slots-n].ne(0).any()
            remain.append(0)
        else:
            assert torch.equal(a[n:],b[:net.slots-n])
            remain.append(int(mask[n:].sum()))
    return remain


def observations(reader,mask,rng,s,extra,stub):
    arms=("plain","hold","empty") if extra else ("plain",)
    original=replay(s)
    results=[]
    net=reader.net
    assert state_distance(original,s)==0 and "eligible" not in vars(net)
    for cond in arms:
        if cond=="hold":
            net.eligible=no_rows
        try:
            for w,d in PROMPTS.items():
                sizes={k:sum(v>=8 for v in reader.tokens(q)) for k,q in d.items()}
                for order in ORDER:
                    use=order[:1] if stub else order
                    x=intervention(s,cond)
                    step=0
                    for pos,(out,t) in enumerate(series(reader,mask,rng,use,w,x)):
                        slot=use[pos]
                        step+=sizes[slot]
                        keep=survival(s,t,net,[step]*12,extra,cond)
                        for j,b in enumerate(out):
                            results.append(dict(memory=cond,text=w,first=order[0],rank=pos+1,
                                                field=slot,index=j,kept=keep[j],contacts=step,reply=b))
        finally:
            if cond=="hold":
                del net.eligible
        assert state_distance(s,original)==0 and "eligible" not in vars(net)
    return results


def public(mode,observed):
    items=list(works())
    result=[]
    for t in observed:
        r=t["reply"]
        x={k:v for k,v in t.items() if k!="reply"}
        x.update(mode=mode,exact=single(r,items[t["index"]][t["field"]]),
                 blocked=r["blocked"],length=len(r["ids"]),ended=int(r["reason"]=="end"))
        result.append(x)
    return result


def settings(f,i,m,phase,origin):
    return dict(model=f+str(i),seed=i,trial=m,phase=phase,code=live_sources(),prompts=PROMPTS,
                weights=origin["sha256"],extra=(m=="once"),cap=CAP,cases=lock())


@torch.inference_mode()
def run(root,f,i,m,phase):
    key=filekey(f,i,m,phase)
    dest=root/key.replace("v2spindle","v2secondask",1)
    dest.mkdir(exist_ok=True)
    reader,port,origin=(fitted if phase=="prior" else prepared)(root,f+str(i),m)
    rng=noises(i)
    base=settings(f,i,m,phase,origin)
    for mode in ("short","long"):
        out=dest/(mode+".json")
        where=dest/(mode+".private")
        actual,stamp,cfg=archive(root,f,i,m,phase,mode)
        assert origin==cfg["origin"] and cfg["choices"]==lock()
        spec=dict(**base,mode=mode,input=stamp)
        if out.exists():
            prev=json.loads(out.read_bytes())
            assert spec==prev["settings"] and digest(where)==prev["hash"]
            continue
        t0=time.monotonic()
        prompts=[[0,1,*reader.tokens(r[mode]),3,2] for r in works()]
        _,init=reader.advance(prompts)
        state,errors=recreate(reader,port.mask,rng,init,actual)
        raw=[]
        if state is not None:
            stub=advance(reader.net,init,[[3]]*12,False)
            for codeword,start in (("draft",state),("stub",stub)):
                branch=observations(reader,port.mask,rng,start,m=="once",codeword=="stub")
                raw.extend(dict(d,history=codeword) for d in branch)
        blob=json.dumps(raw,sort_keys=True,separators=(",",":")).encode()
        if where.is_file():
            assert where.read_bytes()==blob
        else:
            with where.open("xb") as g:
                g.write(blob)
        rows=public(mode,raw)
        seconds=time.monotonic()-t0
        store(out,dict(settings=spec,seconds=seconds,errors=errors,rows=rows,hash=sha256(blob).hexdigest()))
        print(dest.name,mode,len(rows),errors,round(seconds,1),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("root",type=Path)
    arg.add_argument("family",choices=FAMILIES)
    arg.add_argument("seed",type=int,choices=(1,2,3))
    arg.add_argument("trial",choices=MODES)
    arg.add_argument("phase",choices=("prior","after"))
    a=arg.parse_args()
    run(a.root,a.family,a.seed,a.trial,a.phase)
