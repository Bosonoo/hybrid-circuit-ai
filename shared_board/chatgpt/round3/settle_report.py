"""R3TURNR. Recompute all public scores from simulator inputs and response logs."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from settle_world import N,DECKS,SALT,TRIALS,make,LAGS
from settle_cell import CODE,ARMS,LIMIT
from turn_core import TAGS,OUT,WAIT,ASK,REPORT,DECLINE,TICKS
from mep_exam import load
from turn_report import score as original,RAW as PREVIOUS
from canvas_report import write

RAW=(*PREVIOUS,"predict_mse","flat_mse","signal","estimate","energy")


def score(doc,truth):
    stats=original(doc,truth)
    early=torch.tensor(doc["effect"],dtype=torch.float64)/100000
    lag=torch.tensor(doc["delays"])
    assert early.shape==(len(truth),TICKS,3) and lag.shape==(len(truth),len(LAGS),12)
    assert torch.equal(lag[:,0],torch.tensor(doc["decisions"])[:,TRIALS.index("right")])
    assert ((lag[:,:,0]>=0)==stats["ask"][:,None]).all()
    assert (early[:,-1,0]==0).all()
    goal=truth[:,TRIALS.index("right")]
    ok=(lag[:,:,0]==REPORT)&(lag[:,:,2:]==goal[:,None]).all(-1)
    active=early[:,:-1]
    def average(x):
        return x.mean(1)
    result={f"gap{j}":ok[:,i] for i,j in enumerate(LAGS)}
    result.update(predict_mse=average(active[:,:,2]),signal=average(active[:,:,0]),
                  estimate=average(active[:,:,1]),flat_mse=average(active[:,:,0].square()),
                  energy=average(active[:,:,1].square()),stable=early[:,-1,1]<=LIMIT,
                  all_gaps=ok.all(1))
    return {**stats,**result}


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
        info=load(root/(tag+"_fit.json"))
        assert info["tag"]==tag and info["parent"]==doc["weights"]["original"]
        assert info["histories"]==1024 and info["moments"]==57344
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
            assert set(opts)==set(ARMS) and len({v["snapshot"] for v in opts.values()})==1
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
                           direct=90,complete=75,split=85,forecast=90,all_gaps=85)
                cap=dict(unwanted=5,wrong_ask=5,brier=.55)
                fail=[q for q,v in floor.items() if measured[q]<v]+[q for q,v in cap.items() if measured[q]>v]
                who=dict(model=tag[0]+a,**meta)
                rows.append(dict(**who,**measured,passed=int(not fail),failed="|".join(fail)))
                for q,m,u,v in zip(cols,avg,low,high,strict=True):
                    bounds.append(dict(**who,quantity=q,mean=m,lower=u,upper=v))
            for x,y in (("future","original"),("future","motion"),("future","linear"),
                        ("future","one"),("future","shuffle"),("motion","original")):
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
