"""ROLELENS. Non-deployed matched decoders of the WRITELINK story drive."""
from pathlib import Path
from time import monotonic
from random import Random
import os
import sys
os.environ.setdefault("RAYON_NUM_THREADS","1")
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writelink_run as past
from writelink_run import c,w,desk,fit,tokenizer,data,freeze,lamp,panels,readback
from seafold_verify import decode

SEED=301297
SITES=("first","pair","mixture","pulse")
ROLES=("job","tool","effect")
RIVAL=("rival","other","wrong")
GROUPS=("common","far","return")


def scripts():
    return {**past.train.scripts(),**{n:w.digest(Path(__file__).with_name(n+".py"))for n in (
           "rolelens_run","writelink_run","lampdesk_cases","foreshadow_cases","incharacter_cases","seafold_verify")}}


def collect(h,i):
    area=past.root(h,i,"twice")
    start=w.read(area/"exam.json")["proof"]
    assert start==w.read(area/"replay.json")["proof"]and start["seed"]==i and start["arm"]=="twice"
    checked=past.root(h,i)/"check.json"
    assert w.digest(checked)==start["check"]and w.digest(area/"fit.json")==start["trained"]
    assert w.read(checked)["proof"]["plan"]["scripts"]==past.train.scripts()
    for k,v in start["scripts"].items():assert v==w.digest(Path(__file__).with_name(k+".py"))
    words,port,meta=desk.prepare(h,i,"keep")
    assert meta==w.read(checked)["proof"]["plan"]["source"]
    assert w.flat(port)==start["bank"]
    layer=c.create(i,"twice")
    w.load_flat(area/"extra.f32",layer,layer.count,start["head"])
    assert start["head"]==w.read(area/"fit.json")["proof"]["trained"]
    tok=tokenizer(h)
    paper=w.read(h/f"v2seafoldcourse{i}"/"queries.json")
    notes=w.read(h/f"v2foreshadow{i}"/"branches.json")
    deck=past.cards(tok,paper,notes)
    assert w.stamp(deck)==start["deck"]
    cfg=dict(seed=i,source=w.digest(area/"exam.json"),prior=w.digest(area/"replay.json"),
             intake=start["check"],learned=start["trained"],reader=start["bank"],
             interface=start["head"],deck=start["deck"],files=scripts(),lex=w.stamp(words))
    return area,port.requires_grad_(False),layer.requires_grad_(False),dict(zip(words,range(len(words)),strict=True)),\
           tok,deck,torch.tensor(paper["legal"],dtype=torch.bool),start,cfg


def window(port,unit,lex,messages):
    # RC-only path. It receives physical text currents for each owner
    # turn. No samples of the author's previous answer enter this path.
    n=len(messages[0])
    before=port.net.initial(n)
    traces=[]
    for j,lines in enumerate(messages):
        x,_,f=c.post.encode(lines,lex)
        parent=before
        before,view,_,g=c.hear(port,before,x,f)
        rich=c.channels(port.net,c.propagate(port.net,view))
        y=unit.connect(rich)
        pulse,_=unit(y,torch.zeros(n,c.SIZE))
        traces.append(dict(permission=g.tolist(),field=freeze(before.flatten(1)),drive=freeze(pulse)))
    dims=(rich[:,:c.DRAWS].flatten(1),rich.flatten(1),y,pulse)
    return dict(zip(SITES,dims,strict=True)),traces,parent


def direct(port,lex,ctx,rows,q,delayed):
    post=[(z["setup"]+" "if not delayed else "")+k[q+1]for z,k in rows]
    x,r,f=c.post.encode(post,lex)
    _,view,_,_=c.hear(port,ctx,x,f)
    return port.net.select(view,r)


def training(i,port,unit,lex,delay):
    r=Random(SEED+i)
    values=[]
    for _ in range(256):
        group=panels.worlds(r)
        frame=r.choice(panels.ASKS)
        assert len(set(z["setup"]for z in group))==4
        values.extend((z,frame)for z in group)
    target=torch.tensor([[lex[z[q]]for q in ROLES]for z,phrase in values])
    assert target.shape==(1024,3)
    forbidden=set(panels.root.held())
    for row,_ in values[::4]:
        jobs=tuple(sorted(k for k,v in enumerate(panels.root.JOBS)if v[0]in (row["job"],row["rival"])))
        tools=tuple(sorted(k for k,v in enumerate(panels.root.DEVICES)if v[0]in (row["tool"],row["other"])))
        assert len(jobs)==len(tools)==2 and (jobs,tools)not in forbidden
    kind=int(delay)
    activations={k:[]for k in SITES}
    for first in range(0,len(values),16):
        ss=values[first:first+16]
        messages=[[z["setup"]+" "+ask[kind]for z,ask in ss]]
        if delay:messages.extend([[lamp.INTRO[0]]*16,[ask[0]for z,ask in ss]])
        feature,_,_=window(port,unit,lex,messages)
        for k,x in feature.items():activations[k].append(x)
    return {k:torch.cat(xs)for k,xs in activations.items()},target,w.stamp(values)


def ranks(score,truth,rivals):
    assert score.shape==(len(truth),3,131)and score.isfinite().all()
    col=truth[:,:,None]
    margin=score.gather(2,col)-score.gather(2,rivals[:,:,None])
    rank=(score>score.gather(2,col)+1.e-9).sum(-1)+1
    champion=score.argmax(-1,keepdim=True)
    ties=(score.amax(2,keepdim=True)-score).abs().le(1.e-9).sum(-1)>1
    first=champion.squeeze(-1).masked_fill(ties,-1)
    out=[]
    for q in range(len(score)):
        out.append(dict(first=first[q].tolist(),rank=rank[q].tolist(),margin=margin[q,:,0].tolist()))
    return out


def ridge(x,target,xs,perm):
    f=x.double()
    xmean=f.mean(0)
    z=f-xmean
    response=torch.nn.functional.one_hot(target,131).double().flatten(1)
    joint=torch.cat((response,response[perm]),1)
    intercept=joint.mean(0)
    wanted=joint-intercept
    normal=.01*float((z*z).sum(1).mean())
    assert normal>0
    n,d=z.shape
    reduce=d<=n
    a=(z.T@z)if reduce else(z@z.T)
    a.diagonal().add_(normal)
    sol=torch.linalg.solve(a,(z.T@wanted)if reduce else wanted)
    weights=sol if reduce else z.T@sol
    def prediction(s):
        return ((s.double()-xmean)@weights+intercept).reshape(len(s),2,3,131)
    check=prediction(f).argmax(3)
    stats=dict(n=n,d=d,strength=normal,source=freeze(f),labels=freeze(target),project=freeze(weights),
              mean=freeze(xmean),offset=freeze(intercept),scramble=freeze(perm),
              correct=(check==target[:,None]).sum(0).tolist())
    return stats,prediction(xs)


def trial(i,source,port,unit,lex,tok,deck,mask,parent,group,d):
    key=f"{group}_{d}"
    path=source/(key+".json")
    rec=w.read(path)
    assert w.digest(path)==parent["panels"][key]
    chain=deck[key][:-1]
    messages=[[readback(tok,r[1+int(r[0]==0):-2])for r in line]for line in chain]
    features,info,context=window(port,unit,lex,messages)
    delay=group=="return"
    for leg,item,tape in zip(("job","hello","story")if delay else ("story",),info,chain,strict=True):
        old=rec[leg+"_post"]
        assert w.stamp(tape)==old["post"]and all(old[k]==v for k,v in item.items())
    bases=[panels.scene("far"if group=="far"else"common",j+12*int(group=="far"),d)for j in range(12)]
    truths=torch.tensor([[lex[z[q]]for q in ROLES]for z in bases])
    rivals=torch.tensor([[lex[z[q]]for q in RIVAL]for z in bases])
    prompted=torch.stack([direct(port,lex,context,[(z,z["ask"])for z in bases],q,delay)for q in range(3)],1)
    original=list(decode(rec["story"],tok,mask,192))
    alt=list(decode(rec["swap"],tok,mask,192))if delay else None
    if delay:
        assert rec["copy"]==rec["story"]
        donor=w.read(source/f"return_{d^2}.json")
        assert donor["story_post"]["drive"]==rec["source"]
    diagnostic=ranks(prompted,truths,rivals)
    outputs=[]
    for j,z in enumerate(bases):
        r=original[j]
        story=panels.root.story(z,r)
        item=dict(j=j+12*int(group=="far"),d=d,form=group,answer=truths[j].tolist(),other=rivals[j].tolist(),
             story=story["role"],tool=story["tool"],signal=story["signal"],draft=w.stamp(r),probe=diagnostic[j],
             old=int(1.e6*info[0]["permission"][j]),last=int(1.e6*info[-1]["permission"][j]))
        if delay:
            after=alt[j]
            a=r["ids"]
            b=after["ids"]
            k=next((k for k,(u,v)in enumerate(zip(a,b))if u!=v),min(len(a),len(b))if a!=b else -1)
            item.update(changed=int(r!=after),first=k,
                  follows=panels.root.story(panels.scene("common",j,d^2),after)["role"],
                  stayed=panels.root.story(z,after)["role"])
        outputs.append(item)
    seals=dict(file=w.digest(path),drive=freeze(features["pulse"]),nodes={k:freeze(v)for k,v in features.items()})
    return features,outputs,seals


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","replay")
    data.check(h)
    t=monotonic()
    src,port,unit,lex,tok,deck,mask,parent,cfg=collect(h,i)
    groups={}
    reverse=phase=="replay"
    series=lambda x:list(x)[::-1]if reverse else list(x)
    refs={}
    for g in series(GROUPS):
        rows={}
        for d in series(range(4)):
            rows[d]=trial(i,src,port,unit,lex,tok,deck,mask,parent,g,d)
        reps={k:torch.cat([rows[d][0][k]for d in range(4)])for k in SITES}
        cases=[z for d in range(4)for z in rows[d][1]]
        if g=="return":
            for d in range(4):
                a,b=(rows[v][0]["pulse"]for v in (d,d^2))
                for j,gap in enumerate((a-b).square().sum(-1).sqrt().tolist()):
                    rows[d][1][j]["shift"]=gap
        groups[g]=dict(entries=cases,proofs=[rows[d][2]for d in range(4)])
        refs[g]=reps
    for delay in series((False,True)):
        data.free(h)
        x,target,course=training(i,port,unit,lex,delay)
        perm=torch.randperm(len(target),generator=torch.Generator().manual_seed(SEED+i+400))
        for g in series(("return",)if delay else("common","far")):
            result=groups[g]
            truth=torch.tensor([x["answer"]for x in result["entries"]])
            rivals=torch.tensor([x["other"]for x in result["entries"]])
            result.update(course=course,read={})
            for a in series(SITES):
                stats,y=ridge(x[a],target,refs[g][a],perm)
                result["read"][a]=dict(settings=stats,matched=ranks(y[:,0],truth,rivals),blind=ranks(y[:,1],truth,rivals))
    proof=dict(config=cfg,study=groups)
    p=h/f"v2rolelens{i}"
    p.mkdir(exist_ok=True)
    if reverse:assert w.read(p/"exam.json")["proof"]==proof
    dest=p/(phase+".json")
    if dest.exists():assert w.read(dest)["proof"]==proof
    else:fit.write(dest,dict(proof=proof,seconds=monotonic()-t))
    print("ROLELENS",i,phase,w.stamp(proof),round(monotonic()-t,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
