"""Matched fixed-clock comparator on the dropped-contact cases. Synthetic only."""
from pathlib import Path
import argparse
import json
import sys
from hashlib import sha256

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from postmark_cases import visits
from postmark_run import trial
from postmark_mount import mount
from visitkeys import reference,FIXTURE
from keypost_scores import digest,check,summary


def schedule():
    for j,s in enumerate(visits()):
        if s[0] in ("both","retry"):
            yield j,("timer"+s[0],*s[1:])


def test(f,root,kind,seed):
    policy,proof=mount(root,kind,seed,timer=True,edition="postmarkr")
    d=root/("v2postmarkr"+kind+str(seed))
    source=json.loads((d/"result.json").read_bytes())
    assert source["fixture"]==FIXTURE and source["weights"]==proof["weights"]
    assert digest(d/"paths.npz")==source["actions"]
    rows=[]
    paths=[]
    with np.load(d/"paths.npz",allow_pickle=False) as original:
        for j,s in schedule():
            ctrl=source["results"][j]
            prior=original["arr_"+str(j)]
            item,path=trial(f,policy,s)
            rows.append(item)
            paths.append(path)
            check(path,item)
            upto=ctrl["edge_times"][0] if ctrl["edge_times"] else len(prior)
            assert np.array_equal(prior[:upto],path[:upto])
            item.update(index_in_original=j,common=upto)
            if len(rows)%32==0:
                print(kind,seed,s[0],sum(r["exact"] for r in rows[-32:]),
                      sum(r["committed"] for r in rows[-32:]),flush=True)
    save=d/"counter.npz"
    with save.open("xb") as f:
        np.savez_compressed(f,*paths)
    result=dict(kind=kind,seed=seed,weights=proof["weights"],rows=rows,source=source["actions"],
                fixture=FIXTURE,tapes=digest(save))
    with (d/"waitkey.json").open("x",encoding="ascii") as g:
        json.dump(result,g,allow_nan=False)


def emit():
    import report
    data=[]
    panels=[]
    for kind in ("rc","gru"):
        for seed in (1,2,3):
            base=Path("v2postmarkr"+kind+str(seed))
            if not (report.DATA/base/"waitkey.json").is_file():
                continue
            d=report.read(base/"waitkey.json")
            source=report.read(base/"result.json")
            assert d["fixture"]==FIXTURE and d["source"]==source["actions"] and d["weights"]==source["weights"]
            assert digest(report.DATA/base/"counter.npz")==d["tapes"]
            assert digest(report.DATA/base/"paths.npz")==d["source"]
            bundle=[]
            with np.load(report.DATA/base/"paths.npz",allow_pickle=False) as old, np.load(report.DATA/base/"counter.npz",allow_pickle=False) as timer:
                for n,((j,s),r) in enumerate(zip(schedule(),d["rows"],strict=True)):
                    assert j==r["index_in_original"] and r["arm"]==s[0]
                    ref=source["results"][j]
                    k=ref["edge_times"][0] if ref["edge_times"] else ref["ticks"]
                    assert r["common"]==k
                    prior=old["arr_"+str(j)]
                    path=timer["arr_"+str(n)]
                    check(path,r)
                    check(prior,ref)
                    assert np.array_equal(path[:k],prior[:k])
                    bundle.append(dict(kind=kind,seed=seed,layout=s[1],arm=s[0],index=s[2],same=k,
                                       timer_submits=r["committed"],timer_correct=r["exact"],timer_early=r["early"],
                                       timer_down=r["down"],timer_full=r["full"],visible_exact=ref["exact"],visible_full=ref["full"],
                                       visible_early=ref["early"],visible_down=ref["down"],timer=r["trajectory"],visible=ref["trajectory"]))
            data.extend(bundle)
            for arm in ("timerretry","timerboth"):
                r=[t for t in bundle if t["arm"]==arm]
                assert len(r)==32
                a={k:sum(q[k] for q in r) for k in list(r[0])[6:-2]}
                panels.append(dict(kind=kind,seed=seed,arm=arm,n=len(r),wrong=a["timer_submits"]-a["timer_correct"],**a))
    if data:
        report.output("waitkey_pairs.csv",data)
        report.output("waitkey_scores.csv",panels)
        print("timer comparisons",len(data))


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("--run",type=str,choices=("rc","gru"))
    q.add_argument("--seed",type=int,choices=(1,2,3))
    q.add_argument("--fixture",type=Path)
    q.add_argument("--root",type=Path)
    a=q.parse_args()
    if a.run:
        test(reference(a.fixture),a.root,a.run,a.seed)
    else:
        emit()
