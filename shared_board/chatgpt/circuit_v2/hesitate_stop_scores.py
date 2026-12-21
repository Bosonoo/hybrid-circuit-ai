"""HESITATE. Reproduce the stopped practice sampler without writing a checkpoint."""
from pathlib import Path
from collections import defaultdict
import sys
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hesitate_fit as fit
import hesitate_tape as tape
import report


def verify_settings(h,a,i):
    root=fit.folder(h,a,i)
    assert not (root/"practice.json").exists() and not (root/"result.json").exists()
    cfg=fit.read(root/"settings.json")
    assert cfg["arm"]==a and cfg["seed"]==i and cfg["seal"]==fit.LOCK
    assert cfg["code"]=={k:fit.digest(Path(__file__).with_name(k+".py")) for k in cfg["code"]}
    return root,cfg


@torch.no_grad()
def repeat(h,a,i):
    root,cfg=verify_settings(h,a,i)
    _,actor,atlas,config,trained,_,_=fit.parent.load_actor(h,a,i,fit.parent.VARIANT)
    assert fit.sig(fit.parent.inputs(config,trained,fit.parent.VARIANT))==cfg["source"]
    course,_,key=fit.freeze()
    assert key==cfg["seal"] and fit.raw_weights(fit.new(i,"active"))==cfg["initial"]
    all_keys=[]
    records=[]
    counts=defaultdict(lambda:[0,0])
    stamps=[]
    for j,history in enumerate(course):
        values,grade=tape.exercise(actor,atlas,history)
        stamps.append([fit.proof(v) for v in values])
        records.append(grade)
        for slot,y in grade.tolist():
            name="guard" if slot<0 else (*tape.STUDY,history["later"])[slot]
            all_keys.append(name)
            if slot>=0:
                assert y in (0,1)
                counts[name][y]+=1
        if (j+1)%48==0:
            print("replayed",j+1,flush=True)
    labels=torch.cat(records)
    try:
        tape.batches(labels,all_keys,i)
    except ValueError as exc:
        assert str(exc)=="no comparable examples in the practice course"
    else:
        raise AssertionError("original stop did not recur")
    rows=[dict(question=fit.sig(k),miss=v[0],correct=v[1]) for k,v in sorted(counts.items())]
    assert rows and all((r["miss"]==0)!=(r["correct"]==0) for r in rows)
    result=dict(actor=a,seed=i,settings=fit.digest(root/"settings.json"),checker=fit.digest(Path(__file__)),
        source=cfg["source"],proof=fit.sig(stamps),grades=fit.proof(labels),histories=len(course),
        prompts=len(rows),cases=len(labels),hits=sum(v[1] for v in counts.values()),
        misses=sum(v[0] for v in counts.values()),guards=int(labels[:,0].lt(0).sum()),items=rows)
    assert result["hits"]+result["misses"]+result["guards"]==len(labels)
    path=root/"no_pairs.json"
    if not path.exists():
        fit.save(path,result)
    assert fit.read(path)==result
    print("verified stop",result["histories"],len(rows),result["hits"],result["misses"],flush=True)


def emit():
    h=report.DATA
    a,i="bareequalres",3
    path=fit.folder(h,a,i)/"no_pairs.json"
    if not path.exists():
        return
    root,cfg=verify_settings(h,a,i)
    d=report.read(path.relative_to(h))
    assert d["settings"]==fit.digest(root/"settings.json") and d["checker"]==fit.digest(Path(__file__))
    assert d["source"]==cfg["source"] and d["prompts"]==len(d["items"])
    assert d["hits"]==sum(row["correct"] for row in d["items"])
    assert d["misses"]==sum(row["miss"] for row in d["items"])
    assert all((z["miss"]==0)!=(z["correct"]==0) for z in d["items"])
    summary={k:v for k,v in d.items() if k!="items"}
    report.output("hesitate_no_pairs.csv",[dict(summary,inputs=fit.digest(path),pairs=0)])
    report.output("hesitate_practice_forms.csv",d["items"])
    print("HESITATE stopped",d["hits"],d["misses"],0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path,nargs="?")
    args=cli.parse_args()
    if args.h:
        repeat(args.h,"bareequalres",3)
    else:
        emit()
