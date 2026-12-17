"""Read the observation files, verify the paired decks and count failures."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from drift_exam import ARMS,TAGS,CODE,OUT,FORKS,STYLES,SALTS,COUNT,LIMIT,scene,fingerprint
from mep_exam import load
from canvas_report import write

ROOT=OUT/CODE


def audit(k,d,images):
    assert not torch.equal(images[0],images[1]) and not torch.equal(images[0],images[2])
    # Every coarse pixel is bit-identical through an exchange or removal.
    for size in ([4,2] if k=="hidden" else [4]):
        totals=images[:3].reshape(3,COUNT,128//size,size,128//size,size).sum((3,5))
        assert torch.equal(totals[0],totals[1]) and torch.equal(totals[0],totals[2])
    if k!="hidden":
        quarters=images[:3].reshape(3,COUNT,64,2,64,2).sum((3,5))
        assert (quarters[0:1]!=quarters[1:]).flatten(2).any(-1).all()
    assert (d.start-d.targets[:,0]).norm(dim=-1).min()>78.


def pct(x):
    return float(100.*np.mean(x))


def report():
    rows=[]
    decisions=[]
    decks={(s,k):scene(s,k) for s in SALTS for k in STYLES}
    proofs={}
    for (s,k),(d,p) in decks.items():
        audit(k,d,p)
        proofs[s,k]=fingerprint((*d,p))
    for tag in TAGS:
        file=load(ROOT/(tag+"_test.json"))
        assert file["tag"]==tag and file["model"]==load(OUT/"R3LOOK"/(tag+"_all_fit.json"))["model"]
        assert file["n"]==COUNT and file["ticks"]==LIMIT and file["forks"]==list(FORKS)
        for item,(s,k) in zip(file["rows"],decks,strict=True):
            assert (item["salt"],item["style"])==(s,k) and item["deck"]==proofs[s,k]
            assert item["state"]==16497
            assert len({v["start"] for v in item["panels"]})==1
            d,_=decks[s,k]
            first=d.targets[:,0].numpy()
            targets=[first,d.targets[:,1].numpy(),None,first+np.asarray([4.,-4.])]
            result={}
            for panel,arm in zip(item["panels"],ARMS,strict=True):
                assert panel["arm"]==arm and (arm!="periodic" or panel["replay"])
                a=np.asarray(panel["rows"]).reshape(4,COUNT,8)
                end=np.asarray(panel["end"]).reshape(4,COUNT,2)
                assert np.isfinite(a).all() and np.isfinite(end).all()
                assert (a[:,:,3]<=LIMIT).all() and (a[:,:,4]<=a[:,:,3]).all()
                assert (a[:,:,6]+1.e-4>=a[:,:,7]).all()
                for z,t in enumerate(targets):
                    if t is not None:
                        valid=np.linalg.norm(end[z]-t,axis=-1)<1.
                        assert valid[a[z,:,0]==1].all()
                keep,swap,gone,slide=a
                valid_gone=(gone[:,2]<=5)&(gone[:,5]==0)
                paired=(keep[:,0]==1)&(swap[:,0]==1)&valid_gone
                answer=dict(model=tag[0]+arm,seed=int(tag[-1]),salt=s,style=k,
                    start=pct(item["aligned"]),keep=pct(keep[:,0]),swap=pct(swap[:,0]),
                    withdrawal=pct(valid_gone),triple=pct(paired),slide=pct(slide[:,0]),
                    quiet=pct(gone[:,6]==0.),old_px=gone[:,7].mean(),
                    stale_p95=np.percentile(gone[:,7],95),early=pct(swap[:,2]==1),
                    no_false_cut=pct(keep[:,2]==LIMIT+1),swap_time=swap[:,1].mean(),
                    reviews=keep[:,4].mean(),reads=keep[:,3].mean(),moved_reads=swap[:,3].mean())
                rows.append(answer)
                result[arm]=answer
            main=result["periodic"]
            gain=main["triple"]-result["mean"]["triple"]
            lead=result["quarter"]["triple"]-result["mean"]["triple"]
            saved=result["detail"]["reviews"]-main["reviews"]
            stable=(main["triple"]>=90 and main["keep"]>=98 and main["stale_p95"]<=24.01 and saved>=24)
            decisions.append(dict(model=tag[0],seed=int(tag[-1]),salt=s,style=k,
                             saved=saved,advantage=gain,split=lead,passed=int(stable)))
        print(tag,"checked")
    write(ROOT/"per_panel.csv",rows)
    write(ROOT/"decisions.csv",decisions)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
