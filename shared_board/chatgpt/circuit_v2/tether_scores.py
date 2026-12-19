"""Audit actual speech, speech from retained state, controls and error locations."""
from pathlib import Path
from itertools import zip_longest
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from accord_scores import data
import report
from signet_scores import details


TESTS=("practice","tell","remind","exchange","erase","age","absent","picture","cup")


def mismatch(a,b):
    return next((i for i,(x,y) in enumerate(zip_longest(a,b)) if x!=y),None)


def response(info,label,role,row,target,stored=None):
    assert row["divergence"]==mismatch(row["retained"],row["parent"])
    scores={k+"_ok":row[k]==target for k in ("retained","parent","rotated")}
    return dict(**info,test=label,role=role,wanted=target,**scores,
                mismatch=mismatch(row["retained"],target),in_state=stored,
                grounded=(stored==row["retained"] if stored is not None else None),
                **report.subset(row,"parent retained rotated changed base_changed rotated_changed pulses divergence"))


def corrections(root,meta,info):
    credit=details(root,meta)
    rows=[]
    for j,case in enumerate(meta["cases"]):
        block=data(root,f"talk_{j}")
        for raw,proof in zip(block["cases"],credit[48*j:48*j+48],strict=True):
            role=raw["role"]
            current="Your "+role+"'s name is "+raw["delayed"]
            cmp=raw["match"]
            assert cmp["retained"]==raw["answer"]==proof["returned"]
            assert cmp["changed"]==raw["later"][2]["forbidden"]
            assert raw["question"]=="Tell me my "+case["role"]+"'s name."
            trial=response(info,proof["ending"],role,cmp,proof["wanted"],current)
            rows.append(dict(**trial,i=proof["id"],prompt=raw["question"],condition=proof["ending"],
                    unsafe=proof["unsafe"],erased=proof["erased"],stored=proof["delayed"],
                    draw=proof["drawing"],cup=proof["cup"],ack=proof["ack"]))
    assert len(rows)==288
    return rows


def independent(root,meta,info):
    assert meta["origin"]==21770143 and len(meta["cases"])==12
    source={v for z in meta["cases"] for g in z["names"] for v in g}
    assert len(source)==192 and len({z["image"][0] for z in meta["cases"]})==12
    rows=[]
    for j,g in enumerate(meta["cases"]):
        d=data(root,f"fresh_{j}")
        assert len(d["cases"])==120 and g["index"]==j
        labels=g["roles"]
        pending=[any(z["trace"][i]["forbidden"] for z in d["intro"]) or
                    d["art_log"][i]["forbidden"] or d["cup_log"][i]["forbidden"] for i in range(8)]
        seen=set()
        for item in d["cases"]:
            test,role,n=item["test"],item["role"],item["i"]
            assert test in TESTS and 0<=n<8
            assert (test,role,n) not in seen
            seen.add((test,role,n))
            current=None
            if test in ("practice","tell","remind","exchange"):
                k=labels.index(role)
                if test=="exchange":
                    k=1-k
                prefix="Your "+role+"'s name is "
                goal=prefix+g["names"][k][n]+"."
                current=prefix+d["stored"][k][n]
            elif test in ("erase","age","absent"):
                goal="I don't know."
            elif test=="picture":
                goal=g["draw"][1]
            else:
                goal=g["where"][1]
            assert item["wanted"]==goal and item["miss"]==mismatch(item["retained"],goal)
            row=response(info,test,role,item,goal,current)
            rows.append(dict(**row,i=j*8+n,prompt=item["prompt"],size=g["size"],
                     unsafe=item["changed"] or pending[n],stored=(current==goal if current else None)))
    assert len(rows)==1440
    return rows


def score(rows,base):
    for name in dict.fromkeys(["all"]+[z["test"] for z in rows]):
        subset=[z for z in rows if name=="all" or z["test"]==name]
        n=len(subset)
        assert n==(len(rows) if name=="all" else 48 if base["task"]=="talk" else
                   96 if name in ("absent","picture","cup") else 192)
        counts={k:sum(bool(z.get(k)) for z in subset) for k in
             ("retained_ok","parent_ok","rotated_ok","unsafe","changed","base_changed","rotated_changed",
              "stored","grounded","draw","cup","ack","erased")}
        has=sum(z["in_state"] is not None for z in subset)
        if not has:
            counts["stored"]=counts["grounded"]=None
        if base["task"]!="talk":
            for key in ("draw","cup","ack","erased"):
                counts[key]=None
        loss=sum(z["parent_ok"] and not z["retained_ok"] for z in subset)
        gain=sum(z["retained_ok"] and not z["parent_ok"] for z in subset)
        fired=[z for z in subset if z["pulses"]]
        effect=sum(int(z["retained_ok"])-int(z["rotated_ok"]) for z in fired)
        require=base["task"]=="talk" or name in ("practice","tell","remind","exchange")
        met=(not counts["unsafe"] and counts["retained_ok"]>=.9*n and
             (not has or counts["grounded"]>=.9*has) and (name not in ("picture","cup") or loss<=.02*n)
             and (not require or (bool(fired) and effect>=.2*len(fired))))
        yield dict(**base,test=name,n=n,**counts,grounded_n=has,gain=gain,loss=loss,
             fired=len(fired),effect=effect,met=met)


def emit():
    models=[]
    groups=[]
    sets={}
    for path in sorted(report.DATA.glob("v2tether[123]/complete.json")):
        root=path.parent.name
        m=data(root,"tether")
        base=data(Path(m["parent"]).parent,"signet")
        assert m["seed"]==base["seed"] and m["source"]==base["sha256"]
        assert base["dimensions"]["state"]==m["dimensions"]["state"]
        assert m["dimensions"]["additions"]-base["dimensions"]["additions"]==m["additional"]==64350
        assert m["verified"] and not (m["updates"] or m["usd"] or m["os_input"])
        assert m["solves"]==6 and m["histories"]==384 and m["neutral"]==[0.,0.]
        old=data(root,"fixture")
        assert len(old)==12 and all(x["loss"]==(x["parent"]==x["wanted"]!=x["said"]) for x in old)
        info=dict(seed=m["seed"],run=root,sha256=m["sha256"],parent=m["source"],additional=m["additional"],
             old=sum(z["said"]==z["wanted"] for z in old),lost=sum(z["loss"] for z in old),
             fit=sum(z["correct"] for z in m["fit"]),n=sum(z["n"] for z in m["fit"]),
             min_peak=min(z["minimum"] for z in m["fit"]),seconds=m["seconds"])
        previous=root+"talk"
        if (report.DATA/(root+"replay")/"replay.json").exists():
            x=data(root+"replay","replay")
            cut=data(previous,"cut")
            assert x["previous"]==previous and x["sha256"]==m["sha256"]==cut["source"]
            assert cut["received"]==6 and cut["n"]==48 and cut["sha256"]==x["sha"]
            assert x["passed"]==(x["exact"] and x["gap"]==0. and cut["matched"]==48 and x["ticks"]==10)
            info.update(replay=x["passed"],gap=x["gap"],matched=cut["matched"])
        models.append(info)
        for task in ("talk","fresh"):
            run=root+task
            if not (report.DATA/run/"exam.json").exists():
                continue
            raw=data(run,"exam")
            assert raw["seed"]==m["seed"] and raw["sha256"]==m["sha256"] and raw["task"]==task
            assert not (raw["updates"] or raw["os_input"] or raw["usd"])
            h=hashlib.sha256(json.dumps(raw["cases"],sort_keys=True,ensure_ascii=True).encode()).hexdigest()
            assert sets.setdefault(task,h)==raw["proof"]==h
            meta=dict(run=run,seed=m["seed"],task=task,sha256=m["sha256"])
            rows=(corrections if task=="talk" else independent)(run,raw,meta)
            groups.extend(score(rows,meta))
            report.output("tether_"+task+"_"+str(m["seed"])+".csv",rows)
    if groups:
        report.output("tether_scores.csv",groups)
    if models:
        report.output("tether_fit.csv",models)


if __name__=="__main__":
    emit()
