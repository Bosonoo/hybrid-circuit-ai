"""FLYFIRST. Clock-only intervention, clean examiner inputs. No fit or device."""
from pathlib import Path
import sys,time,json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytale_exam as lab
from flytale_exam import history,seal,labels,d,lib
import flyvault_cases as gen

PANELS=("contrast","far")
TIMES=(0,1,7,100)


def site(h,i,a):
    assert i in (1,2,3) and a in lab.c.OWN
    return h/f"v2flyfirst{i}"/a


def code():
    return dict(source=lab.fingerprint(),run=seal(Path(__file__).read_bytes()))


def stats(l,z,y,dot,final):
    cols=torch.arange(len(y[0]))
    timing=dot.roll(-1,0)-1
    timing[-1]=final
    late=labels(l[timing,cols])
    early=labels(l[dot,cols])
    correct=late==y
    firstbad=(~correct)&torch.cat([torch.ones_like(correct[:1]),correct[:-1].long().cummin(0).values.bool()])
    assert firstbad.sum()==(~correct.all(0)).sum()
    before=y[:-1]==y[1:]
    same=(late[1:]==late[:-1])
    scores=torch.stack([early.eq(y).sum(1),correct.sum(1),firstbad.sum(1)],1)
    return dict(before=early[-1].tolist(),after=late[-1].tolist(),events=scores.tolist(),
                changed=int((~before).sum()),flips=int((~same).sum()),effective=int((~before&~same&correct[1:]).sum()),
                all=int(correct.all(0).sum()),tail=seal(l,z),starts=seal(z[0]),full=seal(early,late))


def trial(m,root,obs,tag,j,parent,replay):
    _,w,y,end,dots=obs
    assert (dots[0]==7).all()and w[:7,:,15].eq(1).all()
    suffix=w[7:]
    first=suffix[:1]
    controls=parent["views"][tag+"_ideal"][j]
    idx=torch.arange(len(y[0]))
    assert controls["judge"]==seal(w,y,end,dots)
    prior=first.new_zeros(len(idx),m.width)
    blank=w[:1].expand(100,-1,-1).contiguous()
    _,rest=m.flow(blank)
    assert torch.equal(rest[:1].expand_as(rest),rest)
    assert not torch.equal(rest[0],prior)
    path=root/("%s_%02d.npy"%(tag,j))
    if not replay and not path.exists():
        with path.open("xb")as fp:np.save(fp,rest[0].numpy(),allow_pickle=False)
    carried=torch.from_numpy(np.load(path,allow_pickle=False))
    assert torch.equal(carried,rest[0])
    data={}
    for lag in reversed(TIMES)if replay else TIMES:
        # All scheduled blanks physically step the model.
        x=torch.cat((blank[:lag],suffix))
        l,z=m.flow(x)
        assert z.isfinite().all()
        if lag==7:
            assert torch.equal(x,w)
            assert controls["states"]==seal(z)and controls["levels"]==seal(x)
            assert controls["answers"]==seal(l,labels(l[end,idx]),labels(l[dots[-1],idx]))
        data[str(lag)]=stats(l[lag:],z[lag:],y,dots-7,end[-1]-7)
    assert data["1"]==data["7"]==data["100"]
    for key,init in (("1",carried),("0",prior)):
        l,z=m.flow(suffix,init)
        assert stats(l,z,y,dots-7,end[-1]-7)==data[key]
    # Match the legacy reference at this batch width, identifying
    # any change introduced by batching or floating-point grouping.
    name="briefregular"if tag=="contrast"else"farregular"
    x,truth,e=gen.panel(name)
    sl=slice(48*j,48*j+48)
    assert torch.equal(y,truth[:,sl])
    ll,zz=m.flow(x[:,sl].contiguous())
    assert torch.equal(x[e[:,sl]-1,idx+48*j],w[dots,idx])
    comparison=labels(ll[e[-1,sl],idx])
    assert comparison.tolist()==data["0"]["after"]
    return dict(values=data,again=seal(carried),file=seal(path.read_bytes()),checked=controls["answers"],
                input=seal(w,y,dots,end),small=seal(ll,zz),out=seal(comparison))


def run(h,i,a,mode):
    assert sys.flags.isolated and not sys.flags.optimize
    start=time.monotonic()
    assert mode in ("exam","replay","check")
    replay=mode=="replay"
    m,prior,vault=history.load(h,i,a)
    v=lab.site(h,i,a)
    parent=json.loads((v/"replay.json").read_bytes())["proof"]
    assert parent==json.loads((v/"exam.json").read_bytes())["proof"]
    assert parent["relay"]==prior["last"]and parent["code"]==lab.fingerprint()
    assert parent["ref"]==vault
    proof=dict(seed=i,arm=a,vault=vault,reader=seal((v/"replay.json").read_bytes()),
          model=prior["last"],code=code(),panels={})
    if mode=="check":
        import tempfile
        with tempfile.TemporaryDirectory(dir=h)as temp:
            for panel in PANELS:
                obs=next(d.blocks(panel))
                left,right=[trial(m,Path(temp),obs,panel,0,parent,r)for r in (False,True)]
                assert left==right
        print("FLYFIRST",i,a,"source, leading state, stored state, timing and comparison verified",flush=True)
        return
    root=site(h,i,a)
    root.mkdir(parents=True,exist_ok=True)
    target=root/(mode+".json")
    assert not target.exists()
    for tag in reversed(PANELS)if replay else PANELS:
        group=[trial(m,root,w,tag,j,parent,replay)for j,w in enumerate(d.blocks(tag))]
        assert len(group)==12
        proof["panels"][tag]=group
    assert lib.digest(m)==prior["last"]
    if replay:assert proof==json.loads((root/"exam.json").read_bytes())["proof"]
    lib.save(target,dict(proof=proof,seconds=time.monotonic()-start))
    print("FLYFIRST",i,a,mode,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
