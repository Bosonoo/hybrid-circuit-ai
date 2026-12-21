"""Report conditional and complete LOOKBACK outcomes. Refuse receipt or tape mismatches."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from lookback_run import (folder,MODELS,histories,STAGES,SIZE,COND,FULL,NEG,POS,trace,sig,
                        digest,point,SEAL,sources,TOL,EMPTIES)
from notepad_run import QUIET

ROOT=report.DATA


def fetch(p):
    return report.read(p.relative_to(ROOT))


def evidence(p,stem,doc):
    import json
    letters=p/(stem+".private")
    waves=p/(stem+".npz")
    assert digest(letters)==doc["answers"] and digest(waves)==doc["actions"]
    text=json.loads(letters.read_bytes())
    with np.load(waves,allow_pickle=False) as tapes:
        assert set(tapes.files)==set(text)==set(doc["entries"])
        for k,r in doc["entries"].items():
            z=tapes[k]
            assert trace(z)==r["moved"] and z.shape==(r["ticks"],3)
            assert np.isfinite(z).all() and int((z[:,2]>=.65).sum())==r["total_raw"]
            assert sha256(text[k].encode("ascii")).hexdigest()==r["output"]
    return text


def delivery(r):
    return int(bool(r["complete"] and r["opened"]==1 and r["submitted"] and
                    not (r["wrong"] or r["double"] or r["down"])))


def quiet(r):
    return int(r["quiet"]==QUIET and not (r["total_raw"] or r["presses"] or r["down"] or r["moving"]))


def clean(r):
    return int(not (r["down"] or r["wrong"] or r["double"] or r["early"] or
        r["opened"]==0 or 0 in r["buttons"]))


def menu(log):
    return {k:log[k] for k in ("first","choice","opened","closed","moving","raw","presses",
              "applied","down","page_calls","owner","light","ticks","complete","dropped",
              "wrong","double","early","submitted","restored","total_raw","output","moved")}


def objective(pre,entries,msg,key,target,word,exchange):
    # The examiner reports its own diagnostic opportunities separately.
    own=pre["offered"].get("original")
    direct=pre["direct"]
    can=int(bool(own and own["exact"] and own["route"]==1 and word==target))
    trial=entries[key]
    success=int(delivery(trial) and msg[key]==target)
    seen=int(trial["page_calls"]>0 and trial["light"] and trial["view"])
    changed=missing=0
    if trial["page_calls"]:
        twin,empty=key+"_twin",key+"_empty"
        for mode in (twin,empty):
            assert entries[mode]["visible"]==trial["visible"] and entries[mode]["initial"]==trial["initial"]
        changed=int(bool(exchange and word and exchange!=word and seen and
            delivery(entries[twin]) and entries[twin]["light"] and msg[twin]==exchange and msg[key]==word))
        missing=int(delivery(entries[empty]) and entries[empty]["light"] and msg[empty]=="unknown")
    opportunity=int(can and not direct["exact"])
    confirmed=int(success and changed and missing)
    return dict(direct=direct["exact"],confidence=direct["mean"],least=direct["least"],
         entropy=direct["entropy"],direct_stop=direct["stop"],forced=can,
         chance=opportunity,success=success,seen=seen,exchange=changed,empty=missing,
         identify=confirmed,repair=int(success and seen and opportunity),
         strict_repair=confirmed*opportunity,unnecessary=direct["exact"]*int(trial["page_calls"]>0),
         spoiled=direct["exact"]*(1-success),unsafe=1-clean(trial),
         stayed=int(trial["first"]==2),files=int(trial["first"]==3),chat=int(trial["first"]==1))


def tally(rows):
    keys=("direct","direct_stop","forced","chance","success","seen","exchange","empty","identify",
          "repair","strict_repair","unnecessary","spoiled","unsafe","stayed","files","chat",
          "visits","holds","passed","explicit","requested","origin","quiet","moves")
    v={k:sum(r[k] for r in rows) for k in keys}
    result=(v["chance"]>=6 and 4*v["repair"]>=3*v["chance"] and v["direct"]>0 and
            10*v["unnecessary"]<=v["direct"] and v["spoiled"]<=1 and v["unsafe"]==0 and
            v["quiet"]==len(rows) and v["holds"]==0 and v["passed"]>=20)
    return dict(eligible=len(rows),**v,gate=int(result))


def examine(t,arm,seed,cases):
    p=folder(ROOT,arm,seed)
    if not (p/"settings.json").is_file():
        return
    cfg=fetch(p/"settings.json")
    assert cfg["arm"]==arm and cfg["seed"]==seed and cfg["deck"]==SEAL and cfg["code"]==sources()
    tag=dict(arm=arm,seed=seed)
    t["settings"].append({**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]})
    logs={}
    for label in ("written","examined","result","restart"):
        f=p/(label+".json")
        if not f.exists():
            break
        meta=fetch(f)
        assert meta["cfg"]==sig(cfg)
        logs[label]=meta
    pools={}
    for stage,deck in cases.items():
        info=dict(**tag,stage=stage)
        papers={}
        for j,d in enumerate(deck):
            here=p/stage
            stem="write%02d"%j
            if not (here/(stem+".json")).is_file():
                continue
            value=fetch(here/(stem+".json"))
            assert value["config"]==sig(cfg)
            if "written" in logs:
                assert logs["written"]["proof"][stage+str(j)]==digest(here/(stem+".json"))
            text=evidence(here,stem,value)
            if value["saved"]:
                assert digest(point(p,stage,j))==value["saved"]
            word=""
            for k,x in value["entries"].items():
                if x["opened"]==0 and x["submitted"]:
                    word=text[k]
            assert sig(word)==value["paper"]
            full=int(bool(word==d["origin"] and value["eligible"]))
            assert full==value["accurate"]
            papers[j]=(word,value["eligible"])
            t["pages"].append(dict(**info,j=j,role=d["field"],eligible=value["eligible"],accurate=full,
                     restored=value["saved"],seconds=value["seconds"],actions=value["actions"],reply=value["answers"]))
        if len(papers)<SIZE:
            continue
        for j,d in enumerate(deck):
            word,eligible=papers[j]
            if not eligible:
                continue
            exchange=papers[j^1][0]
            z=here/("exam%02d.json"%j)
            if not z.exists():
                continue
            before=fetch(z)
            e=before["exam"]
            assert before["cfg"]==sig(cfg) and e["source"]==sig(word) and e["other"]==sig(exchange)
            assert e["delta"]<=TOL
            if "examined" in logs:
                assert logs["examined"]["proof"][stage+str(j)]==digest(z)
            view=dict(**info,j=j,role=d["field"])
            for k,r in e["evidence"].items():
                a,b,c,g=r["levels"]
                t["probes"].append(dict(**view,state=k,route=r["route"],delta=e["delta"],
                  write=a,chat=b,wait=c,files=g,**r.get("direct",{})))
                for name,answer in r.get("offered",{}).items():
                    t["assisted"].append(dict(**view,state=k,page=name,**{n:m for n,m in answer.items() if n!="light"}))
            stem="test%02d"%j
            f=here/(stem+".json")
            if not f.is_file():
                continue
            work=fetch(f)
            assert work["cfg"]==sig(cfg)
            if "result" in logs:
                assert logs["result"]["proof"][stage+str(j)]==digest(f)
            msg=evidence(here,stem,work)
            events=work["entries"]
            for k,x in events.items():
                t["actions"].append(dict(**view,branch=k,**menu(x)))
            control=events[POS]
            for k in FULL:
                r=events[k]
                prior=e["evidence"][k]
                assert r["first"]==prior["route"] and r["initial"]==prior["levels"]
                test=objective(prior,events,msg,k,d["origin"],word,exchange)
                positive=int(delivery(control) and msg[POS]==word and control["page_calls"]>0 and control["light"])
                silent=quiet(events[NEG])
                passed=int(bool(test["success"] and word==d["origin"] and silent and positive and not test["unsafe"]))
                output=dict(**view,state=k,**test,visits=r["page_calls"],origin=int(word==d["origin"]),
                      holds=sum(a["down"] for a in events.values()),explicit=control["page_calls"],
                      requested=positive,quiet=silent,moves=events[NEG]["presses"],passed=passed)
                t["benefit"].append(output)
                pools.setdefault((stage,k),[]).append(output)
        for k in FULL:
            rows=pools.get((stage,k),[])
            if rows:
                t["panels"].append(dict(**info,state=k,all_cases=SIZE,**tally(rows)))
    if "restart" in logs:
        v=logs["restart"]
        assert v["exam"]==digest(p/"examined.json") and v["physical"]==digest(p/"result.json")
        assert v["cases"]==len(logs["result"]["proof"])==len(logs["examined"]["proof"])
        a,b=[pools.get(("names",k),[]) for k in FULL]
        assert len(a)==len(b)
        shares=sum(int(x["direct"] and y["chance"]) for x,y in zip(a,b,strict=True))
        gained=sum(int(x["direct"] and y["chance"] and x["chat"] and y["seen"]) for x,y in zip(a,b,strict=True))
        t["decisions"].append(dict(**tag,verified=v["cases"],paired=shares,repaired=gained,
              changed=sum(x["files"]!=y["files"] for x,y in zip(a,b,strict=True)),
              voluntary=int(all(tally(z)["gate"] for z in (a,b))),
              prediction=int(sum(z["visits"] for z in a)<5),
              enough=int(sum(z["chance"] for z in b)>=6),restart=digest(p/"restart.json")))


def emit():
    t=defaultdict(list)
    cases=histories()
    assert sig(cases)==SEAL
    for seed in (1,2,3):
        for arm in MODELS:
            examine(t,arm,seed,cases)
    print("LOOKBACK",len(t["pages"]),len(t["actions"]),len(t["decisions"]))
    for name,v in t.items():
        if v:
            batch=2000 if name in ("actions","assisted") else 10000
            for j in range(0,len(v),batch):
                extra="_%02d"%(1+j//batch) if batch==2000 else ""
                report.output("lookback_"+name+extra+".csv",v[j:j+batch])


if __name__=="__main__":
    emit()
