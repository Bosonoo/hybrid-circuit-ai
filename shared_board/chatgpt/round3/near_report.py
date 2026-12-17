"""Check cover and foil are identical under the cursor before scoring."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from near_exam import (CODE,TAGS,OUT,COUNT,SALTS,STYLES,MODES,FORKS,LIMIT,
                       scene,goals,panels,fingerprint)
from mep_exam import load
from canvas_report import write


def pct(x):
    return float(100.*np.mean(x))


def report():
    folder=OUT/CODE
    decks={(s,k):scene(s,k,COUNT) for s in SALTS for k in STYLES}
    out=[]
    for tag in TAGS:
        a=load(folder/(tag+"_test.json"))
        assert a["model"]==load(OUT/"R3LOOK"/(tag+"_all_fit.json"))["model"]
        assert a["tag"]==tag and a["n"]==COUNT and a["horizon"]==LIMIT and a["forks"]==list(FORKS)
        for r,(s,k) in zip(a["frames"],decks,strict=True):
            assert (s,k)==(r["salt"],r["style"])
            d,images=decks[s,k]
            hand=torch.tensor(r["hand"])
            assert len(set(r["phase"]))>1
            assert torch.all((hand-d.targets[:,0]).norm(dim=-1)<1.)
            boards=panels(d,images,hand)
            assert fingerprint((*d,boards))==r["deck"]
            assert len({v["start"] for v in r["results"]})==1
            for test,m in zip(r["results"],MODES,strict=True):
                assert test["arm"]==m
                visits=np.array(test["rows"]).reshape(len(FORKS),COUNT,6)
                end=np.array(test["end"]).reshape(len(FORKS),COUNT,2)
                assert np.isfinite(visits).all() and np.isfinite(end).all()
                assert np.array_equal(np.linalg.norm(end-goals(d).numpy(),axis=2)<1.,visits[:,:,5])
                active=visits[:,:,3]>0.
                if m!="separate":
                    # Until the first movement both screens are identical.
                    assert np.array_equal(active[-2],active[-1])
                success=visits[:,:,0]==1
                prev=success[0]&success[1]&(visits[2,:,1]<=5)&(visits[2,:,2]==0)
                visible=success[3:6].all(0)
                ambiguity=success[6]&~active[7]
                out.append(dict(model=tag[0]+m,style=k,seed=int(tag[-1]),salt=s,
                        keep=pct(success[0]),swap=pct(success[1]),withdrawal=pct(visits[2,:,1]<=5),
                        triple=pct(prev),immediate=pct(visits[1,:,1]==1),
                        cancel_p95=np.percentile(visits[1,:,1],95),diagonal=pct(success[3]),east=pct(success[4]),
                        north=pct(success[5]),visible=pct(visible),cover=pct(success[6]),
                        wrong=pct(active[7]),twins=pct(ambiguity),views=visits[3:6,:,4].mean(),
                        passed=int(pct(prev)>=90 and pct(visible)>=90 and pct(active[7])<=1),
                        complete=int(pct(prev)>=90 and pct(visible)>=90 and pct(ambiguity)>=90
                                     and pct(active[7])<=1)))
        print(tag,"checked")
    write(folder/"per_panel.csv",out)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
