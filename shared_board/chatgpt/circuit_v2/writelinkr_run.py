"""WRITELINKR • free writing from visible owner turns, no examiner targets."""
from pathlib import Path
from time import monotonic
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writelinkr_train as train
from writelinkr_train import c,w,desk,ref,fit,root,data,tokenizer,readback
from rushes_run import record
from seafold_read import answer,Clock,freeze
import lampdesk_cases as lamp
import foreshadow_cases as panels


def load(h,i,a):
    assert a in c.ALL
    verified=root(h,i)/"check.json"
    config=w.read(verified)["proof"]
    plan=config["plan"]
    assert plan["scripts"]==train.scripts()
    assert plan["seed"]==i and config["labels"]==config["causal"]==1 and config["identity"]==336
    live,book,extra,parent=ref.source(h,i,"cpu","cpu","linked","full")
    assert w.flat(live)==config["driver"]==parent["net"]
    assert parent["projection"]==plan["parent"]["original"]
    words,port,meta=desk.prepare(h,i,"keep")
    assert meta==plan["source"]and w.flat(port)==plan["stamp"]
    layer=c.create(i,a)
    path=root(h,i,a)
    seal=None
    if a!="linked":
        early=w.read(path/"pre.json")["proof"]
        fitted=w.read(path/"fit.json")["proof"]
        params=dict(**plan,arm=a,params=layer.count,entry=w.flat(layer),checked=w.digest(verified))
        assert params==fitted["plan"]==early["plan"]
        assert early["trace"][100:]==fitted["trace"][:10]and early["restart"]==fitted["restart"]
        assert fitted["origin"]==w.digest(path/"pre.json")
        assert len(fitted["trace"])==train.STEPS-100
        w.load_flat(path/"extra.f32",layer,layer.count,fitted["trained"])
        seal=w.digest(path/"fit.json")
    net=c.Author(live,port,layer,words).requires_grad_(False).eval()
    proof=dict(seed=i,arm=a,check=w.digest(verified),trained=seal,configuration=w.stamp(plan),
            net=w.flat(net),parent=parent["net"],head=w.flat(layer),added=layer.count,
            bank=w.flat(port),total=sum(x.numel()for x in net.parameters()),
            scripts={k:w.digest(Path(__file__).with_name(k+".py"))for k in (
            "writelinkr_run","lampdesk_cases","foreshadow_cases","seafold_read","rushes_run")})
    return net,book,extra,proof


def cards(tok,book,extra):
    def wrap(s,first=False):
        line=[k+8 for k in tok.encode(s).ids]
        assert readback(tok,line)==s
        return ([0]if first else[])+[1,*line,3,2]
    decks={}
    for f in ("common","far","return"):
        for d in range(4):
            ref="far"if f=="far"else"common"
            source=(extra if f=="far"else book)[ref][d]
            offset=12 if f=="far"else 0
            rows=[]
            for j in range(offset,offset+12):
                story=panels.scene(ref,j,d)
                which="job"if f=="return"else"story"
                first=wrap(story["setup"]+" "+story["ask"][int(f=="return")],True)
                assert first==source["context"][j]+source[which][j]
                seq=[first]
                if f=="return":seq.extend([wrap(lamp.INTRO[0]),wrap(story["ask"][0])])
                seq.append(wrap(lamp.ASK[0]))
                rows.append(seq)
            decks[f+"_"+str(d)]=[list(r)for r in zip(*rows,strict=True)]
    for g in (0,1):decks["retained_"+str(g)]=[s[12*g:12*g+12]for s in book["retained"]]
    return decks


def prepare(clock,tok,rows,past=None):
    # The same string in two representations. Nothing from a later message.
    first=past is None
    assert len(rows)==12
    assert all(z[-2:]==[3,2]and z[:1+int(first)]==([0,1]if first else[1])for z in rows)
    messages=[readback(tok,s[1+int(first):-2])for s in rows]
    _,advanced=clock.advance([s[:-1] for s in rows],past)
    updated,g=clock.net.intake(advanced,messages)
    assert torch.equal(advanced[:,c.FIELD+c.RANK+c.SIZE:],updated[:,c.FIELD+c.RANK+c.SIZE:])
    return updated,dict(post=w.stamp(rows),acquired=freeze(updated),permission=g.tolist(),
            field=freeze(updated[:,:c.FIELD]),drive=freeze(updated[:,c.FIELD:c.FIELD+c.RANK]))


def draw(clock,mask,from_here,randoms=None):
    return answer(clock,mask,[[2]for _ in range(12)],from_here,randoms)


def swap(x,y):
    v=x.clone()
    v[:,c.FIELD:c.FIELD+c.RANK]=y[:,c.FIELD:c.FIELD+c.RANK]
    assert torch.equal(v[:,:c.FIELD],x[:,:c.FIELD])
    assert torch.equal(v[:,c.FIELD+c.RANK:],x[:,c.FIELD+c.RANK:])
    return v


def save(p,code,draws,reverse):
    if not p.exists():
        assert not reverse
        with p.open("xb")as out:
            np.savez(out,values=code.cpu().numpy(),numbers=draws.cpu().numpy())
    with np.load(p,allow_pickle=False)as z:
        x=torch.from_numpy(z["values"])
        rng=torch.from_numpy(z["numbers"])
    assert torch.equal(x,code)and torch.equal(rng,draws)
    return x,dict(proof=w.digest(p),state=freeze(x),stream=freeze(rng))


@torch.no_grad()
def run(h,i,a,phase):
    data.check(h)
    assert phase in ("check","exam","replay")
    start=monotonic()
    net,book,extra,proof=load(h,i,a)
    tok=tokenizer(h)
    deck=cards(tok,book,extra)
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    draws=torch.tensor(book["noise"],dtype=torch.float64)
    assert draws.shape==(192,24)
    clock=Clock(net,"cpu")
    proof.update(deck=w.stamp(deck),width=clock.buf.size(1),clock=clock.proof,panels={})
    out=root(h,i,a)
    if phase=="check":
        first=[next(panels.generate(i))[0][0][0]]*12
        rows=[[0,1,*[z+8 for z in tok.encode(k).ids],3,2]for k in first]
        state,initial=prepare(clock,tok,rows)
        q,r=draw(clock,mask,state)
        b,e=draw(clock,mask,swap(state,state))
        assert q==b and torch.equal(r,e)
        print("WRITELINKR",i,a,phase,proof["total"],proof["width"],proof["deck"],flush=True)
        return
    reverse=phase=="replay"
    def ordered(seq):return list(reversed(seq))if reverse else seq
    def note(name,rec):
        proof["panels"][name]=record(out/(name+".json"),rec)
        print("WRITELINKR",i,a,phase,name,clock.ticks,round(monotonic()-start,2),flush=True)
    begin=monotonic()
    for f in ordered(("return","common","far","retained")):
        data.free(h)
        if f=="retained":
            for b in ordered(range(2)):
                name=f+"_"+str(b)
                rec={}
                for j in ordered(range(4)):
                    x,info=prepare(clock,tok,deck[name][j])
                    rec[str(j)],_=draw(clock,mask,x)
                    rec["post"+str(j)]=info
                note(name,rec)
            continue
        frames={}
        for d in ordered(range(4)):
            seq=deck[f+"_"+str(d)]
            rec={}
            prior=None
            if f=="return":
                for k,part in enumerate(("job","hello")):
                    x,rec[part+"_post"]=prepare(clock,tok,seq[k],prior)
                    rec[part],prior=draw(clock,mask,x)
            x,rec["story_post"]=prepare(clock,tok,seq[-2],prior)
            frames[d]=(rec,x,seq[-1])
        n=12*int(f=="far")
        noise=draws[:,n:n+12]
        for d in ordered(range(4)):
            rec,x,later=frames[d]
            if f=="return"and d==0:
                x,proof["restart"]=save(out/"pending.npz",x,noise,reverse)
            rec["story"],tail=draw(clock,mask,x,noise)
            cont,rec["name_post"]=prepare(clock,tok,later,tail)
            rec["name"],_=draw(clock,mask,cont)
            if f=="return"and a=="twice":
                # d xor 2 swaps the people while the useful device stays fixed.
                rec["copy"],same=draw(clock,mask,swap(x,x),noise)
                assert rec["story"]==rec["copy"]and torch.equal(tail,same)
                other=frames[d^2][1]
                variant=swap(x,other)
                rec["swap"],_=draw(clock,mask,variant,noise)
                rec["source"]=freeze(other[:,c.FIELD:c.FIELD+c.RANK])
                rec["exchange"]=freeze(variant)
            assert freeze(x)==rec["story_post"]["acquired"]
            note(f+"_"+str(d),rec)
    proof["steps"]=clock.ticks
    assert len(proof["panels"])==14 and w.flat(net)==proof["net"]
    if reverse:assert w.read(out/"exam.json")["proof"]==proof
    fit.write(out/(phase+".json"),dict(proof=proof,seconds=monotonic()-begin,setup=begin-start))
    print("Verified",phase,w.stamp(proof),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
