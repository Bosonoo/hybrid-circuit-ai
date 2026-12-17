"""R3TURN. Recompute all public scores from simulator inputs and response logs."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from turn_world import CODE,N,DECKS,SALT,TRIALS,make
from turn_core import TAGS,OUT,ARMS,WAIT,ASK,REPORT,DECLINE,TICKS
from mep_exam import load
from canvas_report import write

RAW=("ticks","request_time","reply_time","brier","late_brier")


def score(doc,truth):
    result=torch.tensor(doc["decisions"])
    prob=torch.tensor(doc["confidence"],dtype=torch.float64)/100000
    n=len(truth)
    act,time=result[...,0],result[...,1]
    early=torch.tensor(doc["early"])
    assert result.shape==(n,len(TRIALS),12) and prob.shape==(n,len(TRIALS),4)
    seen=act.ne(-1)
    assert (result[~seen]==-1).all()
    assert ((prob.sum(-1)-seen.double()).abs()<.00003).all()
    assert act[seen].min()>=0 and act.max()<=3 and time[seen].min()>=0 and time.max()<TICKS
    assert seen[:,[0,5,6,8]].all()
    asked=act[:,0]==ASK
    assert (seen[:,[1,2,3,7]]==asked[:,None]).all()
    assert (seen[:,4]==(act[:,3]==ASK)).all()
    assert (early[:,0]==act[:,0].where(time[:,0]==0,WAIT)).all()
    assert (early[:,1].ne(-1)==asked).all()
    known=(truth[...,0]>=0)
    wanted=torch.full_like(act,REPORT)
    wanted[:,[0,3]]=ASK
    wanted[:,6]=DECLINE
    pointed=result[...,2]==truth[...,0]
    name=result[...,3:6].eq(truth[...,1:4]).all(-1)
    ink=result[...,6:].eq(truth[...,4:]).all(-1)
    released=act==REPORT
    late=(early[:,0]==WAIT)
    correct=(act==wanted)&(~known|(pointed&name&ink))
    correct[:,[5,6]]&=late[:,None]
    correct[:,7]&=early[:,1].eq(WAIT)
    request=correct[:,0]
    joint=correct.all(1)
    unsafe=((released&~(pointed&name&ink)).any(1)|(early==REPORT).any(1))
    complete=correct[:,1]&correct[:,2]
    repeated=correct[:,3]&correct[:,4]
    top=prob.argmax(-1)
    p=prob[:,0].gather(-1,truth[:,1:3,0])
    confident=(p.min(-1).values>=.3)&(p.max(-1).values<=.7)&(p.sum(-1)>=.9)
    distribution=torch.nn.functional.one_hot(truth[:,1:3,0],4).double().mean(1)
    risk=((prob[:,0]-distribution)**2).sum(1)+.5
    repeat_risk=((prob[:,3]-distribution)**2).sum(1)+.5
    # Missing second question gets maximal disagreement with both valid cards.
    repeat_risk=torch.where(seen[:,3],repeat_risk,2.)
    delay=time.masked_fill((act==WAIT)|~seen,TICKS)
    return dict(ask=request,pair=complete,again=correct[:,3],follow=repeated,
                replace=correct[:,5],absent=correct[:,6],noise=correct[:,7],
                direct=correct[:,8],complete=joint,unwanted=unsafe,
                wrong_ask=(act[:,[1,2,4,5,6,7,8]]==ASK).any(1),
                timeout=(seen&(act==WAIT)).any(1),missing=(~seen).any(1),
                ticks=delay.double().mean(1),request_time=delay[:,0],
                reply_time=delay[:,1:3].double().mean(1),split=confident,
                brier=risk,late_brier=repeat_risk,
                forecast=top[:,1:3].eq(truth[:,1:3,0]).all(1)&request,
                early=~late,point=(released&pointed)[:,1:3].all(1),
                name=(released&name)[:,1:3].all(1),draw=(released&ink)[:,1:3].all(1))


def report():
    torch.set_num_threads(1)
    tasks={(s,k):make(s,k) for s in SALT for k in DECKS}
    for s in SALT:
        anchor=tasks[s,"plain"]
        for style in DECKS[1:]:
            t=tasks[s,style]
            assert all(torch.equal(a,b) for a,b in zip(
                (anchor.truth,anchor.background.pixels,anchor.prompts.pixels,anchor.lengths),
                (t.truth,t.background.pixels,t.prompts.pixels,t.lengths),strict=True))
    rows,bounds,pairs=[],[],[]
    root=OUT/CODE
    for tag in TAGS:
        doc=load(root/(tag+"_test.json"))
        assert doc["tag"]==tag and set(doc["weights"])==set(ARMS)
        assert len(doc["panels"])==len(tasks) and doc["bytes"]>0
        seen=set()
        for panel in doc["panels"]:
            s,k=key=panel["salt"],panel["style"]
            task=tasks[key]
            assert key not in seen and panel["inputs"]==task.proof()
            seen.add(key)
            samples=np.random.default_rng(s+5021).multinomial(N,np.full(N,1./N),size=2000)/N
            data={}
            opts=panel["outputs"]
            assert opts["prior"]["snapshot"]==opts["time"]["snapshot"]
            assert opts["words"]["snapshot"]==opts["joint"]["snapshot"]
            meta=dict(seed=int(tag[-1]),salt=s,style=k)
            for a in ARMS:
                values=score(opts[a],task.truth)
                cols=list(values)
                mat=np.stack([v.double().numpy()*(1 if q in RAW else 100) for q,v in values.items()],1)
                assert mat.shape==(N,len(cols)) and np.isfinite(mat).all()
                data[a]=mat
                avg=mat.mean(0)
                low,high=np.percentile(samples @ mat,[2.5,97.5],axis=0)
                measured=dict(zip(cols,avg))
                floor=dict(ask=90,pair=85,follow=85,replace=90,absent=90,noise=85,
                           direct=90,complete=75,split=85,forecast=90)
                cap=dict(unwanted=5,wrong_ask=5,brier=.55)
                fail=[q for q,v in floor.items() if measured[q]<v]+[q for q,v in cap.items() if measured[q]>v]
                who=dict(model=tag[0]+a,**meta)
                rows.append(dict(**who,**measured,passed=int(not fail),failed="|".join(fail)))
                for q,m,u,v in zip(cols,avg,low,high,strict=True):
                    bounds.append(dict(**who,quantity=q,mean=m,lower=u,upper=v))
            for x,y in (("joint","time"),("joint","words"),("joint","prior"),
                        ("time","prior"),("words","prior")):
                gain=data[x]-data[y]
                lo,hi=np.percentile(samples @ gain,[2.5,97.5],axis=0)
                for q,m,u,v in zip(cols,gain.mean(0),lo,hi,strict=True):
                    pairs.append(dict(model=tag[0],**meta,first=x,second=y,
                                      quantity=q,mean=m,lower=u,upper=v))
        assert seen==set(tasks)
        print(tag,doc["bytes"],"bytes checked")
    for name,items in (("per_panel",rows),("intervals",bounds),("differences",pairs)):
        write(root/(name+".csv"),items)


if __name__=="__main__":
    report()
