"""Practice-only calibration for one conversational author. No new language lessons."""
import os
from pathlib import Path
import sys
from time import monotonic
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twill_cell as c
import twill_cases as cases
from twill_cell import w
from rattan_pack import recover,check_spelling
from whetstone_collect import check,free
from whetstone_train import write
from caesura_cases import prepare
from wicker_run import mass
from twoendsr_run import settings


def folder(h,i):
    assert i in (1,2,3)
    return h/f"v2twill{i}"


def scripts():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in
            ("twill_cell","twill_cases","twill_fit","twoendsr_cell","caesura_cell","rattan_cell",
             "rattan_pack","wickerr_cell","wicker_cell","wicker_cases","wickerr_cases","caesura_cases")}


def reader(h,i,arm):
    assert arm in c.ARMS[1:]
    d=h/f"v2twoendsr{i}"/arm
    fit=w.read(d/"fit.json")["proof"]
    check=w.read(d/"replay.json")["proof"]
    assert check==w.read(d/"exam.json")["proof"]
    spec=fit["setup"]["config"]
    assert spec==check["config"]and spec["seed"]==i and spec["arm"]==arm
    assert spec["scripts"]==settings()
    assert w.digest(d/"fit.json")==check["fit"]and fit["weight"]==w.digest(d/"model.pt")
    region=c.region_model(i,arm)
    region.load_state_dict(torch.load(d/"model.pt",map_location="cpu",weights_only=True),strict=True)
    assert mass(region)==fit["trained"]==check["model"]
    c.drop(region)
    assert all(not hasattr(region,k)for k in ("head","job","use"))
    return region,dict(source=check["model"],weight=fit["weight"],earlier=check["fit"],
                       replay=w.digest(d/"replay.json"),region=w.flat(region))


def pulses(practice):
    # Use the same sensor as the earlier isolated study. No semantic labels.
    groups=[[(row,(0,0,0))for row in group]for group in practice]
    lookup,parts,meta=prepare(groups)
    for k in range(0,len(parts),8):
        block=parts[k:k+8]
        n=max(len(p[0][0])for p in block)
        words=np.concatenate([np.pad(a,((0,0),(0,n-a.shape[1])))for a,_,_ in block])
        lengths=np.concatenate([b for _,b,_ in block])
        yield torch.from_numpy(lookup[words]),torch.from_numpy(lengths)


def fixed(msgs,contact,reference,step=128):
    chunks=[recover(msgs[l:l+step],contact)for l in range(0,len(msgs),step)]
    diff=(torch.cat(chunks)-reference).abs().amax().item()
    assert diff<.001,diff
    return diff


def parity(contact,msgs):
    a=contact.initial(2)
    b=contact.initial(2)
    # Alter every later piece, replay a common prefix. A future message
    # boundary must not reach backwards into the real input queue.
    seq=msgs[0]
    k=len(seq)//2
    x=torch.tensor([seq,seq])
    x[1,k:]=9
    for j in range(k):
        a=contact(x[:,j:j+1],a)
        b=contact(torch.full((2,1),seq[j]),b)
        assert torch.equal(a,b) and torch.equal(a[0],a[1])
    # Retain the entire association across arbitrary outgoing words.
    s=contact.initial(2)
    for v in seq:s=contact(torch.full((2,1),v),s)
    t=contact(torch.tensor([[21],[52]]),s)
    assert torch.equal(t,s)
    assert torch.equal(contact(torch.zeros(2,1,dtype=torch.long),t),contact.initial(2))
    return w.stamp([len(seq),k,w.stamp(s.tolist())])


@torch.inference_mode()
def run(h,i,mode):
    assert mode in ("check","fit","confirm")
    check(h)
    start=monotonic()
    site=folder(h,i)
    site.mkdir(exist_ok=True)
    practice=cases.practice(i)
    if mode=="check":practice=practice[:2]
    assert len(practice)==(2 if mode=="check"else 256)
    chars=c.original.alphabet(h)
    check_spelling(h,chars)
    old,meta=c.original.load(h,i,"linked")
    table=c.sensor(h)
    baseline=c.original.Contact(old,table[:,:-1])
    encode=cases.alphabet(h)
    data=[[1,*encode(s),3,2]for group in practice for s in group]
    pack=list(pulses(practice))
    y=torch.cat([c.read(old,*old.signals(x[:,:,:-1],n))for x,n in pack])
    d=fixed(data,baseline,y)
    proof=dict(variant="tiny"if mode=="check"else "full",seed=i,program=scripts(),control=meta,
               cases=w.stamp(data),count=len(data),pulses=sum(int(n.sum())for _,n in pack),
               target=w.stamp(y.tolist()),old_error=d,ridge=c.PENALTY,parts={})
    timings={}
    for arm in c.ARMS[1:]:
        timer=monotonic()
        region,details=reader(h,i,arm)
        x=torch.cat([c.representation(region,v,n)for v,n in pack])
        m,b=c.fit(x,y)
        net=c.Contact(region,table).install(m,b)
        output=net.convert(x).clamp(-1.,1.)
        assert output.isfinite().all() and output.shape==y.shape
        maximum=fixed(data,net,output)
        stamp=parity(net,data)
        n=sum(p.numel()for p in net.convert.parameters())
        assert n==(c.width(region)+1)*c.LINKS
        proof["parts"][arm]=dict(**details,maximum=maximum,parity=stamp,output=w.stamp(output.tolist()),
            residual=float((output-y).square().mean().sqrt()),map=w.flat(net.convert),count=n,
            actual=sum(p.numel()for p in net.parameters()),state=net.total,table=table.numel())
        if mode!="check":
            target=site/(arm+".f32")
            free(h)
            if mode=="fit" and not target.exists():w.dump_flat(target,net.convert)
            assert w.digest(target)==proof["parts"][arm]["map"]
        timings[arm]=monotonic()-timer
        print(mode,i,arm,"map",n,"step",maximum,"seconds",round(timings[arm],2),flush=True)
    if mode=="confirm":assert proof==w.read(site/"fit.json")["proof"]
    if mode=="fit":
        assert w.read(site/"check.json")["proof"]["program"]==proof["program"]
    write(site/(mode+".json"),dict(proof=proof,seconds=monotonic()-start,timings=timings))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
