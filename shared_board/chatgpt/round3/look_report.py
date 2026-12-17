"""Read stored observations only, regenerate decks for independent verification."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from look_cell import CODE,TAGS,OUT,K,TRAVEL,FITS,ARMS,fingerprint
from look_world import generate,SALTS,STYLES,N
from mep_exam import load
from canvas_report import write

ROOT=OUT/CODE


def read(tag,arm,decks,proofs):
    fit=load(ROOT/(tag+"_"+(arm if arm in FITS else "all")+"_fit.json"))
    result=load(ROOT/(tag+"_"+arm+"_test.json"))
    assert result["tag"]==tag and result["arm"]==arm and result["model"]==fit["model"]
    assert (result["n"],result["k"],result["travel"])==(N,K,TRAVEL)
    assert len(result["rows"])==len(decks)
    rows=[]
    for item,key in zip(result["rows"],decks,strict=True):
        d=decks[key]
        salt,style=key
        assert key==(item["salt"],item["style"]) and item["deck"]==proofs[key]
        if arm=="all":
            assert item["recovery"] and item["swap"]
        data=np.asarray(item["visits"])
        assert data.shape==(N*3,8) and np.isfinite(data).all()
        looks=np.asarray(item["looks"])
        final=np.asarray(item["stop"])
        assert looks.shape==final.shape==(3*N,2) and np.isfinite(final).all()
        target=d.targets.transpose(0,1).reshape(-1,2).numpy()
        a=data[:2*N]
        first=np.linalg.norm(looks[:2*N]-.5-target,axis=1)<1.
        assert np.array_equal(first,a[:,0])
        dist=np.linalg.norm(final[:2*N]-target,axis=1)
        assert (dist[a[:,6]==1]<1.).all()
        assert (a[dist<1.,7]<=K+TRAVEL).all() and np.all((a[:,7]>=1)&(a[:,7]<=K+TRAVEL+1))
        absent=data[2*N:]
        assert np.array_equal(absent[:,4],np.linalg.norm(final[2*N:]-d.start.numpy(),axis=1)>0)
        assert np.all((data[:,3]>=1)&(data[:,3]<=K))
        assert np.all((data[:,2]>=0)&(data[:,2]<=data[:,3]))
        def pct(v):
            return 100.*v.mean()
        def pair(k):
            return pct(a[:,k].reshape(2,N).min(0))
        rows.append(dict(model=tag[0]+arm,seed=int(tag[-1]),style=style,salt=salt,
                    n=N,first=pct(a[:,0]),pair_first=pair(0),ever=pct(a[:,1]),
                    looks=a[:,3].mean(),reached=pct(a[:,6]),pair=pair(6),
                    wrong=pct(a[:,5]),quiet=pct(absent[:,4]==0),time=a[:,7].mean(),
                    within20=pct(a[:,7]<=20),median=np.median(dist)))
    return rows


def report():
    decks={(s,k):generate(s,k) for s in SALTS for k in STYLES}
    proofs={k:fingerprint(d) for k,d in decks.items()}
    panels=[]
    decisions=[]
    for tag in TAGS:
        records={arm:read(tag,arm,decks,proofs) for arm in ARMS}
        for i,key in enumerate(decks):
            data={arm:records[arm][i] for arm in ARMS}
            main=data["all"]
            gap=main["first"]-max(data[k]["first"] for k in ("salient","nearest","sham","random"))
            extra=main["first"]-data["single"]["first"]
            same=key[1].startswith("same")
            gain=main["pair"]-data["no_trace"]["pair"]
            secure=main["wrong"]<=1 and main["quiet"]>=99 and main["pair"]>=90
            accept=secure and (gain>=50 if same else (gap>=30 and main["first"]>=75))
            decisions.append(dict(model=tag[0],seed=int(tag[-1]),style=key[1],salt=key[0],
                                  gap=gap,extra=extra,repeat=gain,passed=int(accept)))
        for xs in records.values():
            panels.extend(xs)
        print(tag,"checked")
    write(ROOT/"per_panel.csv",panels)
    write(ROOT/"decisions.csv",decisions)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
