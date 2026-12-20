"""WHOLEWORD. Free output on new inputs. No target, examples or prefix at inference."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature,digest,atomic,store
from carry_run import change
from wholeword_train import directory,config,read,restore,raw_weights
from wholeword_cell import sensor,Stream,STEPS,Region
from wholeword_course import definitions,proof,open_body,batches,SEAL
from wholeword_cases import MODELS,OLD,VARIANTS
from rollcall_cases import CAP,QUESTIONS
from rollcall_run import source

BATCH=12
OTHER=24
AUDIT=10
VIEWS=("live","erase","swap","sham")


def save(p,item):
    if not p.exists():
        store(p,item)
    assert read(p)==item


def parent_receipt(root,arm,i,weights):
    p=root/("v2rollcallafter"+arm+str(i))
    record=read(p/"result.json")
    cfg=record["settings"]
    assert cfg["arm"]==arm and cfg["seed"]==i and cfg["proof"]==weights
    assert cfg["phase"]=="after" and cfg["code"]==source()
    assert record["private"]==digest(p/"rows.private")
    return p/"rows.private",record["private"]


def files():
    return {k:digest(Path(__file__).with_name(k+".py"))
            for k in ("wholeword_run","carry_run","book_reply","galley_cell")}


def create(root,arm,i):
    place=directory(root,arm,i)
    reader,port,weights=open_body(root,arm,i)
    n=sum(z.numel() for x in reader.net.initial(1) for z in x)
    cfg=read(place/"settings.json")
    assert cfg==config(arm,i,weights,n)
    networks={}
    jobs={}
    for mode in VARIANTS:
        networks[mode],completed=restore(place,mode,i,cfg)
        jobs[mode]=completed["weights"]
    return place/"check",reader,port,networks,cfg,jobs


def code(state):
    return signature([[proof(x) for fields in state.parent for x in fields],
                      [proof(x) for x in state[1:]]])


def fold(state,f):
    return Stream(change(state.parent,f),*(f(z) for z in state[1:]))


def cat(items):
    s=items[0]
    p=tuple(tuple(torch.cat([x.parent[j][k] for x in items])
            for k in range(len(fields))) for j,fields in enumerate(s.parent))
    return Stream(p,*(torch.cat([x[j] for x in items]) for j in range(1,len(s))))


def select(active,new,old):
    def masked(a,b):
        return torch.where(active.view(len(active),*([1]*(a.ndim-1))),a,b)
    p=tuple(tuple(masked(a,b) for a,b in zip(x,y,strict=True))
            for x,y in zip(new.parent,old.parent,strict=True))
    return Stream(p,*(masked(a,b) for a,b in zip(new[1:],old[1:],strict=True)))


def listen(body,port,nets,lines,prior,last,views=("live",)):
    # Preserve live history across lines. Reordering for tensor shapes
    # happens only after any intervention on the correctly paired bank.
    groups=defaultdict(list)
    for j,x in enumerate(lines):
        groups[0 if not prior else len(port.encode(x))].append(j)
    perm=torch.tensor([i for g in groups.values() for i in g])
    undo=torch.argsort(perm)
    assert torch.equal(perm[undo],torch.arange(len(lines)))
    first=next(iter(nets))
    joined=defaultdict(list)
    heads=[]
    for indices in groups.values():
        ix=torch.tensor(indices)
        state=fold(prior[first],lambda x:x[ix]) if prior else None
        raw,parent,pulse=sensor(body,port,nets[first].alphabet,[lines[i] for i in indices],state,last)
        heads.append(raw)
        for name,region in nets.items():
            for view in views:
                bank=region.initial(len(ix)) if not prior else prior[name].bank[ix^int(view=="swap")]
                q=region.receive(pulse,bank,"live" if view=="swap" else view)
                new=Stream(parent,q.bank,q.active,q.gate,torch.zeros(len(ix),dtype=torch.long))
                joined[name,view].append(new)
    ready={k:fold(cat(u),lambda x:x[undo]) for k,u in joined.items()}
    return torch.cat(heads)[undo],ready


def prefix(body,port,nets,history):
    prior={}
    for turn in zip(*history,strict=True):
        _,ready=listen(body,port,nets,batches(turn),prior,False)
        prior={k:ready[k,"live"] for k in nets}
    return prior


def generate(body,mask,region,head,state,limit,parent=False,audit=False):
    n=len(head)
    out=[dict(ids=[],prob=[],blocked=0) for _ in range(n)]
    live=torch.ones(n,dtype=torch.bool)
    trail=[]
    for j in range(limit):
        if live.any():
            scores=head if parent else region.logits(head,state)
            assert torch.isfinite(scores).all()
            shown=scores.masked_fill(~mask,-torch.inf)
            action=shown.argmax(-1)
            prob=shown.double().softmax(-1).gather(-1,action[:,None])[:,0]
            blocked=~mask[scores.argmax(-1)]
            for i in live.nonzero().flatten().tolist():
                r=out[i]
                r["ids"].append(int(action[i]))
                r["prob"].append(float(prob[i]))
                r["blocked"]+=int(blocked[i])
            fresh,nxt=region.step(body,action,state)
            head=torch.where(live[:,None],fresh,head)
            state=select(live,nxt,state)
            live=live&(action!=3)
        if audit and j<AUDIT:
            # No phantom contacts for stopped rows. A finished branch
            # retains its end state while the remaining ones continue.
            trail.append([code(state),proof(head),proof(live),signature(out)])
        if not live.any() and (not audit or len(trail)>=AUDIT):
            break
    assert all(r["ids"][-1]==3 or len(r["ids"])==limit for r in out)
    return out,code(state),trail


def ten_updates(reader,port,nets,prior,lines):
    # Additional unscored branch. Every row processes ten genuinely new
    # input lines, even if the ordinary response ended on its first contact.
    work=prior
    n=len(lines)
    trail={k:[] for k in nets}
    for j in range(AUDIT):
        more=lines if j==0 else ["One moment while I think about page "+str(j)+"."]*n
        h,v=listen(reader.net,port,nets,batches(more),work,True)
        work={}
        for m,net in nets.items():
            ready=v[m,"live"]
            scores=net.logits(h,ready)
            chosen=scores.masked_fill(~port.mask,-torch.inf).argmax(-1)
            raw,state=net.step(reader.net,chosen,ready)
            # One gated response contact. The following line interrupts.
            trail[m].append([proof(scores),proof(chosen),proof(raw),code(state)])
            work[m]=state
    return {k:signature(v) for k,v in trail.items()}


def resume_path(reader,port,nets,prior,lines):
    head,ready=listen(reader.net,port,nets,batches(lines),prior,True)
    outcome={}
    for mode,m in nets.items():
        s=ready[mode,"live"]
        rows,done,trace=generate(reader.net,port.mask,m,head,s,CAP,audit=True)
        assert len(trace)==AUDIT
        outcome[mode]=dict(early=code(prior[mode]),received=code(s),raw=proof(head),
                           steps=trace,replies=signature(rows),final=done)
    for k,v in ten_updates(reader,port,nets,prior,lines).items():
        outcome[k]['interruptions']=v
    return outcome


def encode_snapshot(root,prior):
    item={mode:tuple(s) for mode,s in prior.items()}
    if not root.exists():
        atomic(root,lambda out:torch.save(item,out))
    identity=digest(root)
    restored=decode_snapshot(root,identity)
    assert all(code(prior[m])==code(restored[m]) for m in prior)
    return identity


def decode_snapshot(root,identity):
    assert identity==digest(root)
    raw=torch.load(root,map_location="cpu",weights_only=True)
    assert set(raw)==set(VARIANTS)
    return {mode:Stream(*s) for mode,s in raw.items()}


def settings(cfg,jobs,ref):
    return dict(training=signature(cfg),weights=jobs,baseline=ref,source=files(),batch=BATCH,
                recall=CAP,other=OTHER,steps=AUDIT,variants=list(VARIANTS),views=list(VIEWS),deck=SEAL)


def route(key):
    return key.startswith("fresh_") and key.endswith("_delay")


def group_by_turns(histories):
    groups=defaultdict(list)
    for i,seq in enumerate(histories):
        groups[len(seq)].append(i)
    for indices in groups.values():
        for j in range(0,len(indices),BATCH):
            yield indices[j:j+BATCH]


def collect(reader,port,nets,prior,views,lines,limit,check):
    head,ready=listen(reader.net,port,nets,batches(lines),prior,True,views)
    out=[]
    first=next(iter(nets))
    origin=ready[first,"live"]
    initial=proof(head)
    captured={}
    for which in ("parent",*nets):
        mode=first if which=="parent" else which
        pure=which=="parent"
        for view in (("live",) if pure else views):
            before=ready[mode,view]
            tag=which if view=="live" else which+"_"+view
            if view=="sham":
                assert code(before)==code(ready[mode,"live"])
            records,done,trace=generate(reader.net,port.mask,nets[mode],head,before,limit,
                                         parent=pure,audit=check and view=="live" and not pure)
            assert all(torch.equal(x,y) for fields,f in zip(origin.parent,before.parent,strict=True)
                       for x,y in zip(fields,f,strict=True))
            if view=="sham":
                assert records==saved and done==saved_end
            if view=="live":
                saved,saved_end=records,done
                if not pure and check:
                    captured[mode]=dict(early=code(prior[mode]),received=code(before),raw=proof(head),
                              steps=trace,replies=signature(records),final=done)
            for i,r in enumerate(records):
                if len(out)<=i:
                    out.append({})
                out[i][tag]=dict(**r,opening=None if pure else float(before.opening[i].sigmoid()))
    assert proof(head)==initial
    if check:
        for k,v in ten_updates(reader,port,nets,prior,lines).items():
            captured[k]['interruptions']=v
    return out,captured


def check_history(key,answers,old):
    if not key.startswith(OLD):
        return 0
    deck,field,stage=key.split("_")
    for j,r in enumerate(answers):
        tag=deck+"_"+field+str(j//BATCH)+"_"+("user" if stage=="delay" else "now")
        baseline=old[tag][j%BATCH]["greedy"]
        ids=baseline["ids"]+([3] if baseline["reason"]=="end" else [])
        actual=r["parent"]
        assert ids==actual["ids"] and actual["blocked"]==baseline["blocked"],(key,j)
    return len(answers)


def run(root,arm,i):
    path,reader,port,nets,cfg,jobs=create(root,arm,i)
    path.mkdir(exist_ok=True)
    file,ref=parent_receipt(root,arm,i,cfg["body"])
    params=settings(cfg,jobs,ref)
    save(path/"settings.json",params)
    if (path/"result.json").exists():
        receipt=read(path/"result.json")
        assert receipt["setup"]==signature(params)
        assert receipt["outputs"]==digest(path/"answers.private")
        return
    tests,lessons,lock=definitions(root)
    assert signature(lock)==params["deck"]
    held={k:[x["turns"] for x in rows] for k,rows in tests.items()}
    results={}
    checkpoints={}
    start=time.monotonic()
    for key,histories in held.items():
        limit=OTHER if key=="other" else CAP
        views=VIEWS if route(key) else ("live",)
        check=key=="fresh_name_delay"
        results[key]=[None]*len(histories)
        for ix in group_by_turns(histories):
            prev=prefix(reader.net,port,nets,[histories[j][:-1] for j in ix])
            tail=[histories[j][-1] for j in ix]
            if route(key):
                assert all(ix[t^1]==(n^1) for t,n in enumerate(ix))
            if check:
                num=ix[0]//BATCH
                assert tail==[QUESTIONS[0][num]]*BATCH
                link=encode_snapshot(path/("before"+str(num)+".pt"),prev)
            rows,markers=collect(reader,port,nets,prev,views,tail,limit,check)
            if check:
                checkpoints[str(num)]=dict(prior=link,continuation=markers)
                assert all(len(x["steps"])==AUDIT for x in markers.values())
            for j,r in zip(ix,rows,strict=True):
                results[key][j]=r
        assert all(results[key])
        print(arm,i,key,len(results[key]),round(time.monotonic()-start,2),flush=True)
    # Private prior answers are opened only after every policy branch has ended.
    assert digest(file)==ref
    earlier=read(file)
    n=sum(check_history(k,g,earlier) for k,g in results.items())
    assert n==288 and len(checkpoints)==2
    assert all(raw_weights(x)==jobs[m] for m,x in nets.items())
    assert raw_weights(reader.net)==cfg["body"]["sha256"]
    out=path/"answers.private"
    save(out,results)
    save(path/"result.json",dict(setup=signature(params),outputs=digest(out),
             histories=sum(map(len,results.values())),exact_parent=n,seconds=time.monotonic()-start,
             proofs=checkpoints))


def verify(root,arm,i):
    # Start in a separate process. No earlier question response, raw story
    # or answer list enters the continuation. Only its numeric snapshot and
    # the two subsequent public question strings are supplied.
    t=time.monotonic()
    path,reader,port,nets,cfg,jobs=create(root,arm,i)
    receipt=read(path/"result.json")
    settings0=read(path/"settings.json")
    assert settings0==settings(cfg,jobs,settings0["baseline"])
    assert receipt["setup"]==signature(settings0)
    resumed={}
    for j,question in enumerate(QUESTIONS[0]):
        claimed=receipt["proofs"][str(j)]
        saved=decode_snapshot(path/("before"+str(j)+".pt"),claimed["prior"])
        seen=resume_path(reader,port,nets,saved,[question]*BATCH)
        assert seen==claimed["continuation"]
        resumed[str(j)]=signature(seen)
    out=dict(result=digest(path/"result.json"),replayed=resumed,histories=len(resumed)*BATCH,
             steps=AUDIT,drift=0,variants=len(nets))
    save(path/"restart.json",out)
    print("verified",arm,i,out["histories"],AUDIT,round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("arm",choices=MODELS)
    parser.add_argument("seed",type=int,choices=(1,2,3))
    parser.add_argument("phase",choices=("generate","verify"))
    args=parser.parse_args()
    with torch.inference_mode():
        (run if args.phase=="generate" else verify)(args.root,args.arm,args.seed)
