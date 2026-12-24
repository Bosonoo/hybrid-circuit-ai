"""RAILPASS. Archive synthetic choices and timings together with failed transfer."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from railpass_run import loc,s,g,c
from education_scores import indexed,has
import report


def record(t,i,f,a):
    d=loc(Path(),i,f,a)
    fit=d/"fit.json"
    tested=d/"exam.json"
    step100=d/"step100.json"
    if not any(map(has,(fit,tested,step100))):return
    tag=dict(seed=i,learner=f,arm=a)
    meta,h=indexed(fit if has(fit)else tested if has(tested)else step100)
    if "config"in meta and isinstance(meta["config"],str):
        # The only receipt so far is an interrupted step-100 save.
        t["interrupted"].append(dict(**tag,at=meta["step"],configuration=meta["config"],digest=h))
        return
    cfg=meta["config"]
    assert all(cfg[k]==v for k,v in tag.items())
    assert cfg["base"]==g.sha(g.site(report.DATA,i,f)/"check.json")
    for k,v in cfg["code"].items():assert g.sha(Path(__file__).with_name(k+".py"))==v
    mark=dict(**tag,base=cfg["base"],initial=cfg["initial"],course=cfg["stimuli"],configuration=c.seal(cfg),
              fit=h if has(fit)else "none",trained=int(has(fit)),measured=int(has(tested)),repeated=0,
              restart=0,seconds=meta["seconds"]if has(fit)else 0)
    if has(fit):
        for j in (100,s.STEPS):
            check,r=indexed(d/f"step{j}.json")
            assert check["history"]==c.seal(meta["rows"][:j])and check["config"]==c.seal(cfg)
            assert check["file"]==g.sha(report.DATA/d/f"step{j}.pt")
            t["snapshots"].append(dict(**tag,receipt=r,**check))
        for u in meta["rows"]:
            t["training"].append(dict(**tag,**{k:u[k]for k in ("step","loss","a","b","size")}))
        mark["witness"]=c.seal(meta["rows"][100:110])
    else:mark["witness"]="none"
    if has(tested):
        one,primary=indexed(tested)
        assert one["config"]==cfg
        x=one["proof"]
        t["exams"].append(dict(**tag,primary=primary,seconds=one["seconds"],last=x["weights"],
                    proof=c.seal(x),repeated=int(has(d/"repeat.json"))))
    if has(d/"repeat.json"):
        two,second=indexed(d/"repeat.json")
        assert two["proof"]==x and two["config"]==cfg
        mark.update(repeated=1,restart=10 if a!="frozen"else 0,routes=x["route"])
        t["repeats"].append(dict(**tag,secondary=second,seconds=two["seconds"]))
        for k,r in zip(c.SETS,x["ordinary"],strict=True):
            t["ordinary"].append(dict(**tag,deck=k,choices=r["hits_answers"],right=r["hits"],
                                      nll=r["hits_nll"],ties=r["hits_ties"],trace=r["hits_trace"]))
        for test in s.TESTS:
            seq=x["output"][test]
            for r in seq:t["routes"].append(dict(**tag,test=test,**r))
            stats=s.panel(seq,{},x["ordinary"][1]["hits_answers"])
            assert x["result"][test]==[r["chain"if test=="self"else"endpoint"]for r in stats if r["leg"]in (2,8,16,32)]
    else:mark["routes"]="pending"
    t["attempts"].append(mark)


def emit():
    t=defaultdict(list)
    for f in s.FAMILIES:
        for i in (1,2,3):
            for a in s.KEEP:record(t,i,f,a)
    s.check(t)
    for k,items in t.items():
        for j in range(0,len(items),640):
            report.output(f"railpass_{k}_{j//640+1:03d}.csv",items[j:j+640])
    print("RAILPASS",len(t["attempts"]),len(t["goals"]),[x for x in t["summary"]if x["gain"]])
