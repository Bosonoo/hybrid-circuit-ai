"""FLYBIND. Forward-only tests and reverse-order, fresh process replay."""
from pathlib import Path
import sys,time,json
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybind_run as tr
from flybind_run import c,cell,lib,seal
import flybind_cases as d
import flytaler_exam as earlier
from flytaler_exam import old

HOLDERS=tuple(c.OWN)
LEV=c.READERS+("ideal",)


def directory(h,i,arm):
    assert i in (1,2,3)and arm in cell.ARMS
    return h/f"v2flybind{i}"/arm


def versions():
    return dict(train=tr.code(),earlier=earlier.code(),cases=seal(Path(d.__file__).read_bytes()),
                evaluate=seal(Path(__file__).read_bytes()))


def parent(h,i,a):
    src=earlier.site(h,i,a,"joint")
    x,y=[json.loads((src/(n+".json")).read_bytes())["proof"]for n in ("exam","replay")]
    assert x==y and x["code"]==earlier.code()and x["arm"]==a and x["seed"]==i and x["course"]=="joint"
    return x,seal((src/"replay.json").read_bytes())


def read(view,model):
    x=view[0]
    z,t=model.flow(x)
    assert torch.isfinite(z).all()and torch.isfinite(t).all()
    return z,t,c.contacts(z)


def grade(w,want,p):
    sub=torch.arange(w.shape[1])
    v=want[p,sub]
    u=w[p,sub]
    kind=(u[...,12:]==v[...,12:]).all(-1)
    people=(u[...,6:12]==v[...,6:12]).all(-1)
    exact=(u==v).all(-1)
    extra=((w!=want).any(-1)&want[...,15].bool()).sum(0)
    stats=torch.stack((exact[0].long(),kind[1:].sum(0),people[1:].sum(0),exact[1:].sum(0),extra),1)
    # The token order flips from one sentence to the next on the new
    # composite panels. Store errors by true item independent of order.
    losses=[((~people[1:])&v[1:,:,key].bool()).sum(0)for key in (13,14)]
    return torch.cat((stats,torch.stack(losses,1)),1).view(-1,12,7).sum(1).tolist()


def swap(w):
    z=w.clone()
    z[...,13]=w[...,14]
    z[...,14]=w[...,13]
    return z


def choices(logits,dots,end):
    idx=torch.arange(len(dots[0]))
    a=old.labels(logits[dots,idx])
    b=old.labels(logits[end,idx])
    assert torch.equal(a[:-1],b[:-1])
    allrows=torch.cat((a,b[-1:]),0).reshape(14,-1,12).transpose(0,1).flatten(1)
    strings=["".join("abcdefx"[k]for k in row)for row in allrows.tolist()]
    return strings,seal(logits,b,a[-1])


def one(obs,j,n,models,holders,base,arm,p,again):
    x,y,target,end,dots=obs
    result=dict(ticks=len(x),seen=seal(x),judge=seal(y,target,end,dots),read={},out={},restart={})
    order=-1 if again else 1
    for k in LEV[::order]:
        if k=="ideal":
            w=y
            charge=seal(w)
        else:
            z,t,w=read(obs,models[k])
            charge=seal(z,t)
        result["read"][k]=dict(charge=charge,levels=seal(w),errors=grade(w,y,dots))
        for a in HOLDERS[::order]:
            holder=holders[a]
            for item in d.WORDS[::order]:
                u=w if item=="bag"else swap(w)
                logits,s=holder.flow(u)
                assert torch.isfinite(s).all() and torch.isfinite(logits).all()
                selected,fingerprint=choices(logits,dots,end)
                mark="_".join((k,a,item))
                result["out"][mark]=dict(history=seal(s),answer=fingerprint,values=selected)
                if k=="ideal"or item!="bag":continue
                if n in d.OLD:
                    mode="hard"if c.OWN[a]==k else"cross"
                    earlier=base[a]["views"][n+"_"+mode][j]
                    assert result["seen"]==earlier["seen"]and result["judge"]==earlier["judge"]
                    if arm=="full":
                        assert charge==earlier["reader"]and seal(w)==earlier["levels"]
                        assert seal(s)==earlier["states"]and fingerprint==earlier["answers"]
                if j==0 and n=="standard":
                    # Make irrelevant labels disagree without changing a pixel of input.
                    fake=tuple(torch.zeros_like(v)for v in (y,target,end,dots))
                    assert not torch.equal(fake[0],y)
                    z1,t1,w1=read((x.clone(),*fake),models[k])
                    assert charge==seal(z1,t1) and torch.equal(w,w1)
                    assert all(torch.equal(u0,v0)for u0,v0 in zip(holder.flow(w1),(logits,s)))
                    assert (dots[0]<old.CUT-1).all()and (dots[1]>=old.CUT).all()
                    result["restart"][mark]=old.resume(p/(mark+".npy"),models[k],holder,x,z,w,t,
                                                        logits,s,False,again)
    return result


@torch.no_grad()
def run(h,i,arm,again):
    start=time.monotonic()
    root=directory(h,i,arm)
    root.mkdir(exist_ok=True,parents=True)
    target=root/"exam.json"
    assert target.exists()==again and not (root/"replay.json").exists()
    evidence={}
    pars={}
    ref={}
    holders={}
    models={k:tr.load(h,i,k,arm)[0]for k in c.READERS}
    for a in HOLDERS:
        pars[a],ref[a]=parent(h,i,a)
        holders[a],m,_=old.history.load(h,i,a)
        assert lib.digest(holders[a])==m["last"]==pars[a]["relay"]
    stamps={k:lib.digest(m)for k,m in models.items()}
    if arm=="full":assert all(t["readers"]==stamps for t in pars.values())
    if again:past=json.loads(target.read_bytes())["proof"]
    proof=dict(seed=i,arm=arm,parent=ref,code=versions(),readers=stamps,
               wires={k:tr.wire(m)for k,m in models.items()},
               relays={a:u["relay"]for a,u in pars.items()},tables=evidence)
    assert d.checks()
    for name in d.PANELS[::-1]if again else d.PANELS:
        rows=[]
        for j,obs in enumerate(d.blocks(name)):
            v=one(obs,j,name,models,holders,pars,arm,root,again)
            if again:assert v==past["tables"][name][j],(name,j)
            rows.append(v)
        evidence[name]=rows
        print("FLYBIND",i,arm,name,round(time.monotonic()-start,2),flush=True)
    if again:assert proof==past
    assert all(lib.digest(m)==stamps[k]for k,m in models.items())
    assert all(lib.digest(m)==pars[a]["relay"]for a,m in holders.items())
    lib.save(root/"replay.json"if again else target,dict(proof=proof,seconds=time.monotonic()-start))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h,i,arm=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    assert sys.argv[4]in ("exam","replay")
    run(h,i,arm,sys.argv[4]=="replay")
