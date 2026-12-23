"""RUSHES • matched extra training on frozen observed currents.

Only the ordinary masked reply target weights the loss. The host retains
the unmodified 52M model. Cache provenance is pinned to the original
trainer. No cache or teacher history is present during free evaluation.
"""
from pathlib import Path
import sys
from time import monotonic
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rushes_cell as c
import rattan_exam as ref
from rattan_train import pack,w,fit,data,cell
from wicker_run import weights

RATE=.003
STEPS=1024
SHUFFLE=752936


def folder(h,i,arm):
    assert i in (1,2,3)and arm in c.ALL
    p=h/f"v2rushes{i}"/arm
    p.mkdir(parents=True,exist_ok=True)
    return p


def scripts():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in
        ("rushes_cell","rushes_train","rattan_cell","rattan_train","rattan_pack","rattan_exam",
         "whetstone_train","whetstone_collect","whetstone_cell")}


def ordering(i):
    rng=torch.Generator().manual_seed(SHUFFLE+i)
    return sum((torch.randperm(data.N,generator=rng).tolist()for _ in range(8)),[])


def lesson(h,i):
    base=data.location(h,i,"cpu")
    buf,cols,spec,seal,first=fit.load(base,"cpu","full")
    proof=w.read(base/"collect.json")["proof"]
    home=pack.home(h,i)/"full_linked"
    prior=w.read(home/"fit.json")["proof"]
    pre=w.read(home/"pre.json")["proof"]
    assert prior["spec"]==pre["spec"]and prior["pre"]==w.digest(home/"pre.json")
    assert prior["spec"]["author"]==spec["author"]and prior["spec"]["collect"]==seal
    assert prior["spec"]["source"]==w.digest(Path(ref.t.__file__))
    assert prior["spec"]["parent"]==w.digest(Path(fit.__file__))
    assert prior["spec"]["seed"]==i and prior["spec"]["arm"]=="linked"
    link=cell.make(i,cols,"cpu")
    assert w.flat(link)==first and cols[0]==3
    w.load_flat(home/"extra.f32",link,link.params,prior["trained"])
    link.requires_grad_(False).eval()
    original=buf["live"]
    # The linked model's frozen observation is 64 current and 64 relational values.
    meta=ref.t.aligned(h,i,"full","linked",buf,cols,spec,seal,None)
    assert all(prior["spec"][k]==v for k,v in meta.items())
    assert torch.equal(buf["live"][:,:64],c.base.reduce(original))
    del original,buf["hold"]
    _,directory,_,_=pack.package.paths(h,i)
    x,y,m=data.course(directory,spec)
    assert torch.equal(m,cols)and len(x)==data.N==128
    nturns=0
    offset=0
    output=[]
    for seq,target in zip(x,y,strict=True):
        observed=target.ne(-100)
        loc=torch.nonzero(seq==2)
        opening=seq[observed].eq(2)
        n=len(opening)
        nturns+=len(loc)
        assert len(loc)in (30,32) and len(seq)==16
        rel={k:b[offset:offset+n]for k,b in buf.items()}
        offset+=n
        assert torch.equal(opening,rel["sense"][:,-1].bool())
        assert torch.equal(cols[rel["y"]],target[observed])
        row=loc[:,0]
        serial=(seq==2).long().cumsum(1)[seq==2]-1
        assert serial.min()==0 and serial.max()==3
        positions=4*row+serial
        assert len(positions.unique())==len(loc)
        tokens=opening.long().cumsum(0)-1
        assert tokens.min()==0 and tokens.max()==len(loc)-1
        assert torch.equal(row[tokens],torch.nonzero(observed)[:,0])
        length=torch.bincount(tokens).float()
        turns=rel["live"][opening]
        scale=.5*(opening.float()+1./length[tokens])/len(loc)
        assert abs(float(scale.sum())-1.)<.00001
        output.append((rel,positions,tokens,turns,scale))
    assert offset==proof["count"]and nturns==proof["turns"]==128*31
    return link,output,dict(seed=i,author=spec["author"],guest=w.digest(home/"fit.json"),
         collect=seal,sensor=meta["sensor"],original=prior["trained"],initial=first,turns=nturns,
         tokens=offset,prefix=w.stamp(data.choices()),shuffle=w.stamp(ordering(i)),rate=RATE,steps=STEPS,
         version=str(torch.__version__),scripts=scripts())


def advance(layer,turns,positions):
    data=turns.new_zeros(16*4,c.D)
    data[positions]=turns
    old=data.new_zeros(16,c.D)
    states=[]
    for x in data.view(16,4,c.D).unbind(1):
        old=layer.advance(x,old)
        states.append(old)
    return torch.stack(states,1).reshape(-1,c.D)[positions]


def adjust(net,contact,batch):
    buf,positions,tokens,turns,scale=batch
    trace=advance(net,turns,positions)
    delta,edge=net.adjustments(trace)
    extra=contact(buf["sense"],buf["live"]+delta[tokens])
    scores=buf["raw"]+extra
    # The stop is column zero, all other non-practice pieces keep their
    # original unnormalised scores, grouped only to calculate the denominator.
    stop=scores[:,:1]+edge[tokens]*buf["sense"][:,-1:]
    return torch.cat((stop,scores[:,1:],buf["base"]),1),trace


def update(net,contact,batch,opt):
    opt.zero_grad(set_to_none=True)
    buf,positions,tokens,turns,scale=batch
    scores,z=adjust(net,contact,batch)
    losses=F.cross_entropy(scores,buf["y"],reduction="none")
    loss=losses@scale
    opening=buf["sense"][:,-1].bool()
    assert torch.isfinite(loss)and float(z.abs().max().detach())<=1.00001
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    grad=sum(float(x.grad.detach().square().sum())for k,x in net.named_parameters()if not k.startswith("apply_current"))
    opt.step()
    with torch.no_grad():
        hit=scores.argmax(1)==buf["y"]
        return [float(loss),float(norm),float(losses[opening].mean()),int(hit[opening].sum()),len(scores),grad]


def optimiser(layer):
    return torch.optim.Adam(layer.parameters(),lr=RATE,fused=False,foreach=False)


def check(h,i,contact,panels,spec):
    data.free(h)
    batch=panels[0]
    buf,positions,tokens,turns,scale=batch
    base=torch.cat((buf["raw"]+contact(buf["sense"],buf["live"]),buf["base"]),1)
    notes={}
    for arm in c.ARMS:
        layer=c.create(i,arm)
        opt=optimiser(layer)
        before,trace=adjust(layer,contact,batch)
        assert torch.equal(before,base)
        one=update(layer,contact,batch,opt)
        two=update(layer,contact,batch,opt)
        assert one[1]>0 and one[-1]==0 and two[-1]>0
        after,z=adjust(layer,contact,batch)
        assert not torch.equal(after,before)
        # A different label tensor cannot affect a numerical prediction.
        fake={**buf,"y":buf["y"].roll(5)}
        assert torch.equal(adjust(layer,contact,(fake,*batch[1:]))[0],after)
        # Change every later turn. No first answer can change.
        tampered=turns.clone()
        tampered[positions%4>0]*=-1.
        b=adjust(layer,contact,(buf,positions,tokens,tampered,scale))[0]
        on_first=(positions[tokens]%4==0)
        assert torch.equal(b[on_first],after[on_first])
        # Replacing only the preceding turn cannot affect a no-memory arm.
        alt=turns.clone()
        alt[positions%4==0]*=-1.
        changed=adjust(layer,contact,(buf,positions,tokens,alt,scale))[0]
        assert torch.equal(changed[~on_first],after[~on_first])==(arm=="now")
        notes[arm]=dict(first=one,second=two,count=layer.count)
    # Serial drive, including the original 52M and its complete state.
    source,_,_,evidence=ref.source(h,i,"cpu","cpu","linked","full")
    assert evidence["projection"]==spec["original"]
    _,directory,_,_=pack.package.paths(h,i)
    cfg=w.read(data.location(h,i,"cpu")/"collect.json")["proof"]["config"]
    x,_,_=data.course(directory,cfg)
    row=x[0,0:3]
    live=c.Writer(source,c.create(i,"carry")).eval()
    old=source.initial(3)
    state=live.initial(3)
    n=0
    with torch.no_grad():
        for y in row[:,:112].unbind(1):
            first,state=live(y[:,None],state)
            oldout,old=source(y[:,None],old)
            assert torch.equal(first,oldout)
            assert all(torch.equal(a,b)for l,r in zip(state[1:],old,strict=True)for a,b in zip(l,r,strict=True))
            n+=int(y.eq(2).sum())
    assert n>0 and w.flat(source)==evidence["net"]
    receipt=dict(spec=spec,checks=notes,steps=3*112,openings=n,unchanged=1,labels=1,causal=1,parent=evidence["net"])
    fit.write(folder(h,i,"linked")/"check.json",dict(proof=receipt))
    print("RUSHES check",i,receipt["steps"],n,len(batch[0]["y"]),{k:v["count"]for k,v in notes.items()},flush=True)


def train(h,i,phase):
    data.check(h)
    t0=monotonic()
    contact,panels,info=lesson(h,i)
    order=ordering(i)
    assert len(order)==STEPS
    if phase=="check":
        check(h,i,contact,panels,info)
        return
    receipt=folder(h,i,"linked")/"check.json"
    assert w.read(receipt)["proof"]["spec"]==info
    for arm in c.ARMS:
        data.free(h)
        now=monotonic()
        site=folder(h,i,arm)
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
        assert w.flat(contact)==plan["original"]
        done=monotonic()
        fit.write(probe if early else site/"fit.json",dict(proof=proof,seconds=done-now,elapsed=done-t0))
        print("RUSHES",i,arm,phase,len(log),log[-1][:4],round(done-now,2),flush=True)


if __name__=="__main__":
    assert sys.argv[3]in ("check","pre","fit")
    train(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
