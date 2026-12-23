"""Cross-check the two anchor panels against the saved TOWLINE comparisons."""
import sys
import csv
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from towpath_scores import c,trial,total,np


def load(part):
    for p in sorted(Path(__file__).parent.glob("metrics/"+part+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="")as f:yield from csv.DictReader(f)


def key(z):
    return int(z["seed"]),z["arm"],z["wording"]


def main():
    assert not sys.flags.optimize
    anchors={(int(r["seed"]),r["arm"],r["form"],int(r["j"])):r["answers"]
        for r in load("towline_patterns")if r["branch"]=="ordinary"and not int(r["reversed"])}
    groups=defaultdict(dict)
    for z in load("towpath_patterns"):
        i,a,w=key(z)
        j=int(z["j"])
        x=groups[key(z)]
        assert j not in x and w in trial.ARMS and a in c.ARMS
        if w in ("common","both"):
            assert anchors[i,a,"common"if w=="common"else"novel",j]==z["pattern"]
        x[j]=list(map(int,z["pattern"].split("_")))
    meta={}
    seen=set()
    for z in load("towpath_totals"):
        i,a,w=key(z)
        if i not in meta:meta[i]=c.data(i)[0]["vocab"]
        vocab=meta[i]
        y=np.asarray([vocab.index(t)for _,t in trial.inputs(w)]).reshape(24,4,3)
        x=np.array([groups[key(z)][j]for j in range(24)]).reshape(y.shape)
        assert (x>=0).all() and (x<len(vocab)).all()
        exact=(x==y).all(axis=2)
        assert int(z["full"])==sum(all(row)for row in exact)
        assert all(int(z[k])==v for k,v in total(x,y,trial.literal(vocab)).items())
        for q in c.TASKS:
            assert int(z[q])+sum(int(t)for k,t in z.items()if k.startswith(q+"_as_"))==96
        assert key(z)not in seen
        seen.add(key(z))
    assert seen==set(groups) and seen and len(seen)==len(meta)*28
    print("TOWPATH",len(seen),"panels verified")


if __name__=="__main__":main()
