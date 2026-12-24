"""Temporary labelled practice projections, ordinary language loss and reset parity."""
from pathlib import Path
from time import monotonic
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import braid_cell as c
import writelink_train as parent
from writelink_train import (data,fit,ref,prior,w,ordering,optimiser,STEPS,weights,
             desk,tokenizer,prompts,readback)
from incharacter_cases import JOBS,DEVICES

AUX=.25


def scripts():
    return {**parent.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))
        for k in ("braid_train","braid_cell","foreshadow_data","foreshadow_cases","incharacter_cases")}}


def root(h,i,a="linked"):
    assert i in (1,2,3)and a in c.ALL
    dest=h/f"v2braid{i}"/a
    dest.mkdir(exist_ok=True,parents=True)
    return dest


def lesson(h,i):
    link,old,info,port,words=parent.lesson(h,i)
    file=h/f"v2writelink{i}"/"linked"/"check.json"
    assert w.read(file)["proof"]["plan"]==info
    _,folder,_,_=ref.pack.package.paths(h,i)
    settings=w.read(data.location(h,i,"cpu")/"collect.json")["proof"]["config"]
    source=w.read(folder/"deck.json")
    assert settings["study"]==w.digest(folder/"deck.json")
    proof=w.digest(folder/"forecast.i16")
    assert proof==source["payload"]["forecast.i16"]
    raw=np.fromfile(folder/"forecast.i16",dtype="<i2").reshape(1024,16,4,5)
    y=torch.tensor(raw[settings["picks"]],dtype=torch.long)
    x,_,_=data.course(folder,settings)
    tables=[[words.index(q[k])for q in group] for group,k in ((JOBS,0),(DEVICES,0),(DEVICES,1))]
    rows=[]
    actual=0
    tags=[]
    for seq,labels,z in zip(x,y,old,strict=True):
        buf,pos,idx,both,fresh,scale=z
        hinted=labels.reshape(64,5)[pos]
        assert torch.equal(hinted[:,0],torch.nonzero(seq==2)[:,1])
        assert (hinted[:,2]==hinted[:,3]).all()and ((hinted[:,1:4]==-100).all(1)==(hinted[:,1]<0)).all()
        keep=hinted[:,1]>=0
        target=torch.full((len(pos),3),c.V,dtype=torch.long)
        for k,table in enumerate(tables):
            target[keep,k]=torch.tensor(table)[hinted[keep,k+1]]
        assert keep.any()and (~keep).any()
        actual+=int(keep.sum())
        with torch.no_grad():
            base=buf["raw"]+link(buf["sense"],buf["live"])
        rows.append((dict(buf,fixed=base),pos,idx,both,fresh,scale,target))
        tags.append(ref.r.freeze(target))
    cfg=dict(info,scripts=scripts(),label=proof,earlier=w.digest(file),course=w.stamp(tags),
                marked=actual,aux=AUX,role_map=w.stamp(tables))
    return link,rows,cfg,port,words


def adjust(layer,contact,batch):
    buf,pos,idx,both,_,scale,_=batch
    evidence,logits=layer.read(both)
    turns=both.new_zeros(64,c.D)
    turns[pos]=evidence
    now=turns.new_zeros(16,c.RANK)
    states=[]
    for x in turns.reshape(16,4,-1).unbind(1):
        now=layer.next(x,now)
        states.append(now)
    alive=torch.stack(states,1).reshape(64,-1)[pos]
    extra=layer.speak(buf["sense"],alive[idx])
    scores=torch.cat((buf["fixed"]+extra,buf["base"]),1)
    return scores,logits


def update(layer,contact,batch,opt):
    opt.zero_grad(set_to_none=True)
    scores,logits=adjust(layer,contact,batch)
    buf,*_,scale,hint=batch
    losses=F.cross_entropy(scores,buf["y"],reduction="none")
    verbal=losses @ scale
    teacher=F.cross_entropy(logits.flatten(0,1),hint.flatten())
    loss=verbal+(0. if layer.kind=="plain" else AUX)*teacher
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
    grad=float(layer.activity.weight.grad.detach().square().sum())
    opt.step()
    with torch.no_grad():
        hit=scores.argmax(1)==buf["y"]
        first=buf["sense"][:,-1].bool()
        right=logits.argmax(-1)==hint
        n=hint[:,0]!=c.V
        return [float(loss),float(norm),float(losses[first].mean()),int(hit[first].sum()),len(scores),grad,
               float(verbal),float(teacher),int(n.sum()),len(n),*[int(x)for x in right[n].sum(0)],int(right[~n].all(1).sum())]


def check(h,i,link,rows,info,port,words):
    buf,pos,idx,u,y,scale,hint=rows[0]
    old=torch.cat((buf["raw"]+link(buf["sense"],buf["live"]),buf["base"]),1)
    assert not torch.equal(u,y)
    evidence={}
    for a in c.ARMS:
        layer=c.create(i,a,link.cols)
        opt=optimiser(layer)
        assert torch.equal(adjust(layer,link,rows[0])[0],old)
        first=update(layer,link,rows[0],opt)
        second=update(layer,link,rows[0],opt)
        assert first[5]==0 and second[5]>0
        now=adjust(layer,link,rows[0])[0]
        assert not torch.equal(now,old)
        clone=dict(buf,y=buf["y"].roll(3))
        assert torch.equal(now,adjust(layer,link,(clone,pos,idx,u,y,scale,hint.roll(1,0)))[0])
        x=u.clone()
        x[pos%4>0]*=-1.
        result=adjust(layer,link,(buf,pos,idx,x,y,scale,hint))[0]
        start=pos[idx]%4==0
        assert torch.equal(result[start],now[start])and not torch.equal(result,now)
        if a=="once":
            changed=u.clone()
            changed[:,c.DRAWS:]=1.
            assert torch.equal(now,adjust(layer,link,(buf,pos,idx,changed,y,scale,hint))[0])
        evidence[a]=dict(first=first,second=second,extra=layer.count)
    writer,_,_,about=ref.source(h,i,"cpu","cpu","linked","full")
    assert about["projection"]==info["parent"]["original"]
    live=c.Author(writer,port,c.create(i,"twice",link.cols),words)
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
        assert torch.equal(start[:,c.FIELD+c.RANK:],after[:,c.FIELD+c.RANK:])
        assert not torch.equal(start[:,:c.FIELD],after[:,:c.FIELD])
        assert not torch.equal(start[:,c.FIELD:c.FIELD+c.RANK],after[:,c.FIELD:c.FIELD+c.RANK])
        state=((after[:,:c.FIELD],after[:,c.FIELD:c.FIELD+c.RANK]),)+state[1:]
        for v in seq[:,:112].unbind(1):
            a,state=live(v[:,None],state)
            b,prev=writer(v[:,None],prev)
            assert torch.equal(a,b)
            assert torch.equal(ref.r.reader.pack(state[1:]),ref.r.reader.pack(prev))
    assert w.flat(writer)==about["net"] and w.flat(port)==info["stamp"]
    proof=dict(plan=info,verified=evidence,identity=336,driver=about["net"],
               source=ref.r.freeze(after),gates=ref.r.freeze(gate),causal=1,labels=1)
    fit.write(root(h,i)/"check.json",dict(proof=proof))
    print("BRAID check",i,proof["identity"],w.stamp(proof),flush=True)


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
        layer=c.create(i,arm,contact.cols)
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
            if j<2:assert row[1]>0 and (row[5]>0)==bool(j)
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
        print("BRAID",i,arm,phase,len(log),log[-1][:4],round(done-now,2),flush=True)


if __name__=="__main__":
    assert sys.argv[3]in ("check","pre","fit")
    train(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
