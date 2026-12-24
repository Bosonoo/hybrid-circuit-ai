"""WRITELINKR. Practice-only turns with frozen observation parity and restart."""
from pathlib import Path
from time import monotonic
import sys
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writelinkr_cell as c
import pagekeep_run as desk
import rushes_train as prior
from rushes_train import data,fit,w,ref,ordering,weights,optimiser,STEPS


def scripts():
    return {**prior.scripts(),**desk.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))
            for k in ("rushes_train","writelinkr_cell","writelinkr_train")}}


def root(h,i,a="linked"):
    assert i in (1,2,3)and a in c.ALL
    dest=h/f"v2writelinkr{i}"/a
    dest.mkdir(parents=True,exist_ok=True)
    return dest


def tokenizer(h):
    p=h/"v2books/edition1/alphabet.json"
    assert w.digest(p)==w.ALPHABET
    return Tokenizer.from_file(str(p))


def readback(tok,line):
    indices=[n-8 for n in line]
    assert len(indices)>0 and min(indices)>=0
    raw=tok.decode(indices)
    assert tok.encode(raw).ids==indices
    return raw


def prompts(tok,row):
    request=None
    for k in row:
        if k==1:
            assert request is None
            request=[]
        elif k==2:
            assert request and request[-1]==3
            yield readback(tok,request[:-1])
            request=None
        elif request is not None:request.append(k)
    assert request is None


@torch.no_grad()
def enrich(port,lex,lines,positions):
    raw,age,f=c.post.encode(lines,lex)
    n=len(positions)
    assert n==len(lines)
    owner=positions//4
    running=port.net.initial(16)
    prior=port.net.initial(n)
    for j in range(4):
        idx=positions%4==j
        before=running[owner[idx]]
        prior[idx]=before
        next_value,_,_,_=c.hear(port,before,raw[idx],f[idx])
        running[owner[idx]]=next_value
    _,state,post,g=c.hear(port,prior,raw,f)
    # Recover the exact ingredient of the existing question read.
    z=c.propagate(port.net,state)
    hints=age+.1*state[:,0]
    hints=hints*(state[:,0].sum(-1,keepdim=True)/hints.sum(-1,keepdim=True).clamp_min(1.e-7))
    q=(hints @ port.net.query).softmax(-1)
    base=(z*q[:,None]).sum(-1)
    expected=9.*(base+base @ port.net.mix)
    assert torch.equal(expected,port.net.select(state,age))
    x=c.channels(port.net,z)
    y=c.channels(port.net,c.propagate(port.net,post))
    assert torch.equal(x[positions%4==0],y[positions%4==0])
    return x,y,g


def lesson(h,i):
    link,raw,cfg=prior.lesson(h,i)
    words,port,meta=desk.prepare(h,i,"keep")
    port.requires_grad_(False).eval()
    lex={word:j for j,word in enumerate(words)}
    _,folder,_,_=ref.pack.package.paths(h,i)
    settings=w.read(data.location(h,i,"cpu")/"collect.json")["proof"]["config"]
    x,_,_=data.course(folder,settings)
    tok=tokenizer(h)
    rows=[]
    tags=[]
    for grid,item in zip(x,raw,strict=True):
        buf,pos,tokens,_,scale=item
        msgs=[s for v in grid.tolist()for s in prompts(tok,v)]
        u,y,g=enrich(port,lex,msgs,pos)
        rows.append((buf,pos,tokens,u,y,scale))
        tags.append([w.stamp(msgs),*[ref.r.freeze(z)for z in (u,y,g)]])
    config=dict(parent=cfg,source=meta,reading=w.stamp(tags),scripts=scripts(),seed=i,
                count=len(rows),step=STEPS,rate=prior.RATE,clip=1,stamp=w.flat(port))
    return link,rows,config,port,words


def return_path(layer,evidence,positions):
    x=layer.connect(evidence)
    if layer.kind!="gru":
        return layer(x,x.new_zeros(len(x),c.SIZE))[0]
    data=x.new_zeros(64,c.H*c.V)
    data[positions]=x
    old=x.new_zeros(16,c.SIZE)
    draws=[]
    for observe in data.reshape(16,4,-1).unbind(1):
        pulse,old=layer(observe,old)
        draws.append(pulse)
    return torch.stack(draws,1).reshape(64,-1)[positions]


def adjust(layer,contact,batch):
    buf,pos,idx,both,fresh,scale=batch
    pulse=return_path(layer,fresh if layer.kind=="current"else both,pos)
    extra=c.modulation(contact,buf["sense"],buf["live"],pulse[idx])
    return torch.cat((buf["raw"]+extra,buf["base"]),1)


def update(layer,contact,batch,opt):
    opt.zero_grad(set_to_none=True)
    scores=adjust(layer,contact,batch)
    buf,*_,scale=batch
    losses=F.cross_entropy(scores,buf["y"],reduction="none")
    loss=losses @ scale
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
    grad=float(layer.blend.grad.detach().square().sum())
    opt.step()
    with torch.no_grad():
        hit=scores.argmax(1)==buf["y"]
        first=buf["sense"][:,-1].bool()
        return [float(loss),float(norm),float(losses[first].mean()),int(hit[first].sum()),len(scores),grad]


def check(h,i,link,rows,info,port,words):
    buf,pos,idx,u,y,scale=rows[0]
    old=torch.cat((buf["raw"]+link(buf["sense"],buf["live"]),buf["base"]),1)
    assert not torch.equal(u,y)
    evidence={}
    for a in c.ARMS:
        layer=c.create(i,a)
        sample=layer.connect(u)
        assert torch.equal(layer.connect(-u),-sample)
        assert not layer.connect(torch.zeros_like(u)).any()
        assert sample.view(-1,c.V).norm(dim=-1).max()<=1.000001
        assert torch.any(sample<0) and torch.any(sample>0)
        opt=optimiser(layer)
        assert torch.equal(adjust(layer,link,rows[0]),old)
        first=update(layer,link,rows[0],opt)
        second=update(layer,link,rows[0],opt)
        assert first[-1]==0 and second[-1]>0
        now=adjust(layer,link,rows[0])
        assert not torch.equal(now,old)
        clone=dict(buf,y=buf["y"].roll(3))
        assert torch.equal(now,adjust(layer,link,(clone,pos,idx,u,y,scale)))
        x,z=u.clone(),y.clone()
        x[pos%4>0]*=-1.
        z[pos%4>0]*=-1.
        result=adjust(layer,link,(buf,pos,idx,x,z,scale))
        start=pos[idx]%4==0
        assert torch.equal(result[start],now[start])and not torch.equal(result,now)
        same=adjust(layer,link,(buf,pos,idx,y,y,scale))
        assert torch.equal(now,same)==(a=="current")
        if a=="once":
            changed=u.clone()
            changed[:,c.DRAWS:]=1.
            assert torch.equal(now,adjust(layer,link,(buf,pos,idx,changed,y,scale)))
        evidence[a]=dict(first=first,second=second,extra=layer.count)
    writer,_,_,about=ref.source(h,i,"cpu","cpu","linked","full")
    assert about["projection"]==info["parent"]["original"]
    live=c.Author(writer,port,c.create(i,"twice"),words)
    _,folder,_,_=ref.pack.package.paths(h,i)
    settings=w.read(data.location(h,i,"cpu")/"collect.json")["proof"]["config"]
    x,_,_=data.course(folder,settings)
    seq=x[0,:3]
    text=[next(prompts(tokenizer(h),v))for v in seq.tolist()]
    state=live.initial(3)
    prev=writer.initial(3)
    with torch.no_grad():
        start=ref.r.reader.pack(state)
        after,gate=live.intake(start,text)
        assert torch.equal(start[:,c.FIELD:],after[:,c.FIELD:])and not torch.equal(start,after)
        state=((after[:,:c.FIELD],*state[0][1:]),)+state[1:]
        for v in seq[:,:112].unbind(1):
            a,state=live(v[:,None],state)
            b,prev=writer(v[:,None],prev)
            assert torch.equal(a,b)
            assert torch.equal(ref.r.reader.pack(state[1:]),ref.r.reader.pack(prev))
    assert w.flat(writer)==about["net"] and w.flat(port)==info["stamp"]
    proof=dict(plan=info,verified=evidence,identity=336,driver=about["net"],
               source=ref.r.freeze(after),gates=ref.r.freeze(gate),causal=1,labels=1)
    fit.write(root(h,i)/"check.json",dict(proof=proof))
    print("WRITELINKR check",i,proof["identity"],w.stamp(proof),flush=True)


def train(h,i,phase):
    data.check(h)
    t0=monotonic()
    contact,panels,info,port,words=lesson(h,i)
    order=ordering(i)
    assert len(order)==STEPS
    if phase=="check":
        check(h,i,contact,panels,info,port,words)
        return
    receipt=root(h,i,"linked")/"check.json"
    assert w.read(receipt)["proof"]["plan"]==info
    for arm in c.ARMS:
        data.free(h)
        now=monotonic()
        site=root(h,i,arm)
        layer=c.create(i,arm)
        probe=site/"pre.json"
        point=site/"point100.pt"
        opt=optimiser(layer)
        plan=dict(**info,arm=arm,params=layer.count,entry=w.flat(layer),checked=w.digest(receipt))
        early=phase=="pre"
        log=[]
        proof=dict(plan=plan)
        if not early:
            ref0=w.read(probe)["proof"]
            assert plan==ref0["plan"]and w.digest(point)==ref0["point"]
            checkpoint=torch.load(point,map_location="cpu",weights_only=True)
            assert checkpoint["plan"]==plan
            layer.load_state_dict(checkpoint["layer"],strict=True)
            opt.load_state_dict(checkpoint["optimizer"])
            assert w.flat(layer)==ref0["anchor"]
        for j in range(0 if early else 100,110 if early else STEPS):
            if j%128==0:data.free(h)
            row=update(layer,contact,panels[order[j]],opt)
            if j<2:assert row[1]>0 and (row[-1]>0)==bool(j)
            log.append(row)
            if j==99:
                proof["anchor"]=w.flat(layer)
                proof["point"]=weights(point,dict(plan=plan,layer=layer.state_dict(),optimizer=opt.state_dict()))
            if j==109:
                proof["restart"]=w.flat(layer)
                if not early:assert ref0["restart"]==proof["restart"]and log==ref0["trace"][100:]
        proof["trace"]=log
        if not early:
            proof.update(origin=w.digest(probe),trained=w.flat(layer))
            assert proof["trained"]!=plan["entry"]
            fit.save(site/"extra.f32",fit.native_bytes(layer))
            assert w.digest(site/"extra.f32")==proof["trained"]
        assert w.flat(contact)==plan["parent"]["original"] and w.flat(port)==plan["stamp"]
        done=monotonic()
        fit.write(probe if early else site/"fit.json",dict(proof=proof,seconds=done-now,elapsed=done-t0))
        print("WRITELINKR",i,arm,phase,len(log),log[-1][:4],round(done-now,2),flush=True)


if __name__=="__main__":
    assert sys.argv[3]in ("check","pre","fit")
    train(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
