"""Public counts from frozen COMMA replays. All switches are relative to the original comma."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import comma as study
import comma_cases as design
from codicil_scores import canonical,stats,COL

ROOT=report.DATA


def get(p):
    return report.read(p.relative_to(ROOT))


def measures(x):
    out=x[:,[COL["choice"+str(i)] for i in range(3)]]
    valid=x[:,COL["three"]]==1
    repeat=(np.diff(np.sort(out,axis=1),axis=1)==0).any(1)&valid
    same=(out[:,1]==out[:,2])&valid
    return dict(repeat=repeat.astype(int),double_end=same.astype(int))


def compare(v,y):
    called=v[:,COL["go"]]==1
    original=y[:,COL["go"]]==1
    repaired=(v[:,COL["seq"]]>y[:,COL["seq"]])
    broken=(v[:,COL["seq"]]<y[:,COL["seq"]])
    n,m=measures(v),measures(y)
    return dict(**stats(v,y),added=int((called&~original).sum()),removed=int((original&~called).sum()),
        wrong_permission=int(len(v)-v[:,COL["permit_right"]].sum()),
        repeat=int(n["repeat"].sum()),double_end=int(n["double_end"].sum()),
        new_repeat=int((n["repeat"]>m["repeat"]).sum()),lost_repeat=int((n["repeat"]<m["repeat"]).sum()),
        repairs_on_repeats=int((m["repeat"]*repaired).sum()),
        spoils_to_repeats=int((n["repeat"]*broken).sum()))


def check(t,a,i):
    p=study.folder(ROOT,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    assert cfg==study.proof(ROOT,a,i)
    src=ROOT/("v2almanac"+a+str(i))
    prior=get(src/"question.json")
    tag=dict(family=a,seed=i)
    t["settings"].append(dict(**tag,alphabet=cfg["alphabet"],seal=cfg["course"],
        points="|".join(str(v) for v in cfg["pieces"]),settings=study.digest(p/"settings.json"),
        prompt=cfg["question_tensor"],original=cfg["original"],baseline=cfg["baseline"],**cfg["training"],
        **{"code_"+k:v for k,v in cfg["code"].items()}))
    standard={}
    for mark in design.MARKS:
        path=p/(mark+".json")
        if not path.is_file():
            return
        z=get(path)
        assert z["settings"]==study.digest(p/"settings.json")
        assert z["sense"]["course"]==design.sign(design.scenes(mark))
        for s in ("history","start","rail","optical"):
            assert prior["sense"][s]==z["sense"][s]
        t["runs"].append(dict(**tag,punctuation=mark,receipt=study.digest(path),seconds=z["seconds"],
                              **{k:z["sense"][k] for k in ("optical","course","history","start","after","images")}))
        for arm,tests in z["results"].items():
            assert set(tests)==({"normal",*design.BLOCKS} if mark=="comma" else {"normal"})
            for version in ("answer","bypass"):
                if mark=="comma":
                    standard[arm,version]=canonical(np.asarray(tests["normal"][version]))
                    assert np.array_equal(standard[arm,version][::6][:,[0,1,-4,-3,-2,-1]],
                                           np.asarray(prior["receipts"][arm][version])[:,4])
                ref=standard[arm,version]
                for k,values in tests.items():
                    result=canonical(np.asarray(values[version]))
                    if k!="normal":
                        assert np.array_equal(result[:,:2],ref[:,:2])
                    for j,(cue,_,_,go) in enumerate(design.SPECS):
                        v,y=result[j::6],ref[j::6]
                        assert len(v)==len(y)==48
                        assert np.array_equal(v[:,COL["go"]]==go,v[:,COL["permit_right"]])
                        meta=dict(**tag,wiring=arm,readout=version,punctuation=mark,hold=k,cue=cue)
                        gate=values["gate"]
                        levels={} if gate is None else {"gate"+str(idx):round(float(x),7)
                                for idx,x in enumerate(np.asarray(gate)[j::6].mean(0))}
                        t["totals"].append(dict(**meta,n=len(v),wanted=go,**compare(v,y),**levels,
                                 state=values["hash"],proof=design.sign(v.tolist())))
                        if mark=="comma" and k!="normal" and cue!="pad":
                            continue
                        # Per-history outcomes for all printed sets plus every one-tick pad control.
                        t["paired"].append(dict(**meta,
                            **{s:"".join(str(int(x)) for x in v[:,COL[s]]) for s in
                               ("seq","exact","a","b","c","three","go")},
                            repeat="".join(str(x) for x in measures(v)["repeat"])))


def emit():
    t=defaultdict(list)
    for a in study.FAMILIES:
        for i in (1,2,3):
            check(t,a,i)
    print("COMMA",*[len(t[k]) for k in ("settings","runs","totals","paired")])
    for k,rows in t.items():
        for j in range(0,len(rows),1000):
            report.output("comma_"+k+"_%02d.csv"%(j//1000+1),rows[j:j+1000])


if __name__=="__main__":
    emit()
