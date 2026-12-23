"""RATTAN. Fit the extra influence only. No auxiliary classifier is retained."""
from pathlib import Path
import sys
from time import monotonic
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rattan_pack as pack
from rattan_pack import c,d as data,fit,w
from whetstone_train import save,write,native_bytes,LR,EPOCHS,SUB,ORDER,MIX,shuffled
from whetstone_collect import cell


def identity(folder,i,dev,arm,mode):
    assert arm in c.ARMS and mode in ("tiny","full")and dev=="cpu"
    return folder/(mode+"_"+arm)


def aligned(h,i,mode,arm,buf,cols,info,seal,perm):
    folder=pack.home(h,i)
    meta=w.read(folder/(mode+".json"))["proof"]
    path=folder/(mode+".npz")
    assert meta["pack"]==w.digest(path)and meta["table"]==w.digest(Path(pack.__file__))
    assert meta["seed"]==i and meta["collect"]==seal and meta["author"]==info["author"]
    assert meta["size"]==c.SIZE and meta["columns"]==len(cols)and meta["mode"]==mode
    region="pooled"if arm=="pooled"else "linked"
    config=meta["regions"][region]
    assert config["code"]==c.scripts()and config["maximum"]<.001
    if mode=="tiny":assert config["check"]["same"]==config["check"]["causal"]==1
    else:
        assert w.read(pack.home(h,1)/"tiny_linked/fit.json")["proof"]["spec"]["mode"]=="tiny"
    _,lesson,_,_=pack.package.paths(h,i)
    x,y,selected=data.course(lesson,info)
    if mode=="tiny":x,y=x[:2],y[:2]
    assert torch.equal(cols,selected)
    user=list(pack.raw_messages(x))
    assert w.stamp(user)==meta["incoming"]and len(user)==meta["turns"]
    at=pack.aligned(user,x,y)
    assert torch.equal(cols[buf["y"]],y[y!=-100])
    assert torch.equal(buf["sense"][:,-1].bool(),x[y!=-100]==2)
    with np.load(path,allow_pickle=False)as a:
        assert np.array_equal(a["positions"],at.numpy())
        mat=torch.from_numpy(a[region])
    assert mat.shape==(len(user),c.LINKS)and torch.isfinite(mat).all()
    assert len(at)==len(buf["live"])==meta["count"]
    observed=mat[at[perm]if arm=="shuffled"else at]
    piece=c.reduce(buf["live"])
    buf["live"]=torch.cat((piece,observed),dim=1)
    assert buf["live"].shape==buf["hold"].shape
    return dict(region=config["region"],fields=config["fields"],sensor=w.digest(folder/(mode+".json")),
                stamp=meta["pack"],positions=meta["positions"],count=meta["count"],turns=meta["turns"])


def epoch(arm,layer,opt,buf,i,j,perm,dev):
    # Any requested shuffling has already been applied to the new half only.
    return fit.train_epoch("live",layer,opt,buf,i,j,perm,dev)


def run(h,i,arm,dev,mode,how):
    t0=monotonic()
    data.check(h)
    assert how in ("pre","fit")
    folder=data.location(h,i,dev)
    site=identity(pack.home(h,i),i,dev,arm,mode)
    site.mkdir(exist_ok=True)
    buf,cols,info,seal,initial=fit.load(folder,dev,mode)
    layer=cell.make(i,cols,dev)
    assert w.flat(layer)==initial
    perm=shuffled(buf["live"],i)
    size=perm.numel()
    assert torch.equal(torch.sort(perm).values,torch.arange(size)) and not (perm==torch.arange(size)).any()
    fingerprint=w.stamp(perm.tolist())
    perm=perm.to(dev)
    opt=torch.optim.Adam(layer.parameters(),lr=LR,foreach=False,fused=False)
    proof=dict(seed=i,arm=arm,device=dev,mode=mode,author=info["author"],collect=seal,source=w.digest(Path(__file__)),
        init=initial,epochs=EPOCHS,rate=LR,batch=SUB,order=ORDER,mix=MIX,permutation=fingerprint,params=layer.params)
    proof.update(aligned(h,i,mode,arm,buf,cols,info,seal,perm),parent=w.digest(Path(fit.__file__)))
    pre=site/"pre.json"
    saved=site/"two.pt"
    updates=[]
    start=monotonic()
    if how=="pre":
        for j in range(2):
            updates.append(epoch(arm,layer,opt,buf,i,j,perm,dev))
        data.free(h)
        if not saved.exists():
            with saved.open("xb")as f:
                torch.save(dict(weights=layer.state_dict(),optim=opt.state_dict(),proof=proof,updates=updates),f)
        else:
            earlier=torch.load(saved,map_location="cpu",weights_only=True)
            assert earlier["proof"]==proof and earlier["updates"]==updates
        witness=epoch(arm,layer,opt,buf,i,2,perm,dev)
        out=dict(spec=proof,updates=updates,checkpoint=w.digest(saved),witness=witness)
        write(pre,dict(proof=out,setup=start-t0,elapsed=monotonic()-start))
        print(how,i,arm,updates[-1]["loss"],round(monotonic()-start,2),flush=True)
        return
    baseline=w.read(pre)["proof"]
    assert baseline["spec"]==proof and baseline["checkpoint"]==w.digest(saved)
    obj=torch.load(saved,map_location="cpu",weights_only=True)
    assert obj["proof"]==proof and obj["updates"]==baseline["updates"]
    layer.load_state_dict(obj["weights"],strict=True)
    opt.load_state_dict(obj["optim"])
    assert w.flat(layer)==obj["updates"][-1]["mass"]
    for j in range(2,EPOCHS):
        z=epoch(arm,layer,opt,buf,i,j,perm,dev)
        if j==2:assert z==baseline["witness"]
        updates.append(z)
    save(site/"extra.f32",native_bytes(layer))
    assert w.digest(site/"extra.f32")==w.flat(layer)
    out=dict(spec=proof,updates=updates,pre=w.digest(pre),trained=w.flat(layer))
    write(site/"fit.json",dict(proof=out,setup=start-t0,elapsed=monotonic()-start))
    print(how,i,arm,updates[-1]["loss"],round(monotonic()-start,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
