"""WINGDRIFT. Record actual deposits and change later write eligibility in simulation."""
from pathlib import Path
from time import monotonic
import sys,os,shutil
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wingspar_run as r
from wingspar_world import select
from wingspar_cell import permit
from wingcase_run import Record,cell,change,TOL
from wingspar_run import stamp,read,digest,signature,raw_weights

ARMS=("dense","three")
LENGTHS={"crowd":5,"eight":9,"reverse":2}


def site(h,i):return h/f"v2wingdrift{i}"


def scripts():
    return {**r.scripts(),**{k:digest(Path(__file__).with_name(k+".py"))for k in ("wingcase_run","wingdrift_run")}}


class Watch(Record):
    def __init__(self,net,arm,later):
        super().__init__(net)
        self.arm=arm
        self.later=later

    def tick(self,hand,image,state):
        # A diagnostic intervention after the first feedback frame.
        self.net.arm=self.later if self.steps else self.arm
        return super().tick(hand,image,state)


def ledger(log,art,answer,layout,waves):
    net=log.net
    assert cell.GAIN==14 and cell.SIZE==32
    val=net.encode(torch.as_tensor(art,dtype=torch.float32))
    j=torch.arange(256)
    d=(val[j,answer]-val[j,1-answer]).double()*(14/32)
    def margin(x):return (x.double()*d).sum(1)
    first=log.steps[0][0]
    assert first.shape==d.shape==(256,32) and not first.any()
    survived=first.double()
    later=first.double()
    error=0.
    marks=[]
    traces=[]
    for k,(prior,key,mark,after)in enumerate(log.steps):
        if k:assert torch.equal(prior,log.steps[k-1][3])
        hold,write=change(net,prior,key,mark)
        mask=permit(key,log.later if k else log.arm)
        hold=torch.where(mask,hold,1.).double()
        write=torch.where(mask,write,0.).double()
        survived=survived*hold if k else after.double()
        if k:later=later*hold+write
        err=torch.stack(((survived+later-after.double()).abs().amax(1),
            (prior.double()*hold+write-after.double()).abs().amax(1),
            (margin(after)-margin(survived)-margin(later)).abs()),1).amax(1)
        assert float(err.max())<TOL
        error=max(error,float(err.max()))
        traces.append(stamp(*[x.numpy()for x in (prior,key,mark,after)]))
        marks.append(torch.stack((margin(after),margin(survived),margin(later),
                  margin(write),margin((hold-1.)*prior),mark.any(1).double(),err),1).tolist())
    # Score differences are measured independently in both final layouts.
    for b in (0,1):
        y=answer^layout^b
        q=waves["again"+str(b)+"_q"].astype(float)
        ix=np.arange(len(q))
        error=max(error,float(np.abs(q[ix,y]-q[ix,1-y]-margin(after).numpy()).max()))
    assert error<TOL
    return marks,traces,error


def conduct(net,hand,arm,later,k,ref):
    observe=Watch(net,arm,later)
    waves,log=r.trial(observe,hand,k,"fresh")
    stats,_,pairs=r.score(k,log,waves,"fresh")
    evidence=stamp(*(waves[v]for v in sorted(waves)))
    output=dict(stats=stats,evidence=evidence,world=log["scene"],card=signature(log),
         pairs={name:"".join("1"if v else "0"for v in vals)for name,vals in pairs.items()})
    if later==arm:assert output==ref
    else:assert output["world"]==ref["world"]
    assert len(observe.steps)==LENGTHS[k]
    _,cards,_,truth,order=select(k,"fresh")
    marks,traces,error=ledger(observe,cards[0][0],truth,order,waves)
    return dict(result=output,states=traces,details=marks if later==arm and k=="eight"else [],
        error=error,first=stamp(waves["pick0_actual"],waves["pick0_raw"],waves["pick0_drive"]))


def examine(h,i,kind,cfg,hand,a,rev):
    p=r.site(h,i,kind,a)
    config=dict(**cfg,arm=a)
    assert config==read(p/"config.json")
    net=r.encoded(p,config)
    v=read(p/"exam.json")["proof"]
    assert v==read(p/"replay.json")["proof"] and v["fit"]==digest(p/"fit.json")
    assert v["config"]==signature(config)
    b="three"if a=="dense"else"dense"
    measures={}
    todo=[(a,k)for k in LENGTHS]+[(b,k)for k in ("eight","reverse")]
    for later,k in reversed(todo)if rev else todo:
        measures[later+"_"+k]=conduct(net,hand,a,later,k,v["results"]["fresh_"+k])
    assert len({z["first"]for z in measures.values()})==1
    assert len({z["states"][0]for z in measures.values()})==1
    assert measures[a+"_crowd"]["states"]==measures[a+"_eight"]["states"][:5]
    assert raw_weights(net)==digest(p/"parameters.f32")and raw_weights(hand)==cfg["hand"]
    return dict(weights=raw_weights(net),hand=cfg["hand"],source=digest(p/"exam.json"),
                replay=digest(p/"replay.json"),values=measures)


@torch.inference_mode()
def run(h,i,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3)and phase in ("check","exam","replay")
    assert shutil.disk_usage(h).free>=17*1024**3
    start=monotonic()
    rev=phase=="replay"
    proof=dict(seed=i,scripts=scripts(),runs={})
    for kind in r.KINDS[::-1]if rev else r.KINDS:
        cfg,hand,_=r.validate(h,i,kind)
        for a in ARMS[::-1]if rev else ARMS:
            if phase=="check"and a!="three":continue
            z=examine(h,i,kind,cfg,hand,a,rev)
            proof["runs"][kind+"_"+a]=z
            print("WINGDRIFT",i,phase,kind,a,max(q["error"]for q in z["values"].values()),
                     round(monotonic()-start,2),flush=True)
    if phase=="check":return
    p=site(h,i)
    p.mkdir(exist_ok=True)
    if rev:assert proof==read(p/"exam.json")["proof"]
    dst=p/(phase+".json")
    if dst.exists():assert proof==read(dst)["proof"]
    else:r.store(dst,dict(proof=proof,seconds=monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
