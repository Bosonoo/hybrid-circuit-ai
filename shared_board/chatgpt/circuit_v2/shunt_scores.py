"""Recount acknowledgements and compound statements from actual replies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json
import hashlib
import report
from accord_scores import data
from defer_conversation import DRAW,CUP


def compare_reply(row):
    key=row["new"] if row["target"] else row["old"]
    expected="Okay, your "+row["role"]+"'s name is "+key+"."
    told=row["said"]
    end=row["stored"]
    exact=told==expected
    recorded=(told=="Okay, your "+row["role"]+"'s name is "+end and bool(end))
    refused=(row["target"] and end==row["old"]+".")
    withdrawal=(not row["target"] and row["new"] in told)
    irrelevant=not any(text in told for text in (row["role"]+"'s name",row["old"],row["new"]))
    return dict(ack=exact,grounded=recorded,missed=refused,misleading=not exact and recorded,
                confirmed_wrong=withdrawal,other_topic=irrelevant)


def simple(path,cfg,group):
    task=cfg["task"]
    for j,info in enumerate(cfg["cases"]):
        case=data(path,f"{task}_{j}")
        role=info["role"]
        assert case["old"]==info["old"] and case["new"]==info["new"]
        assert len(case["cases"])==48
        for i,row in enumerate(case["cases"]):
            n=i%8
            condition=info["conditions"][i//8]
            assert row["condition"]==condition["label"] and condition["desired"]==row["target"]
            assert row["role"]==role and row["i"]==n and row["heard"]==condition["lines"][n]
            assert row["old"]==info["old"][n] and row["new"]==info["new"][n]
            assert row["prefix"]==case["cases"][i+8 if row["target"] else i-8]["prefix"]
            key=row["new"] if row["target"] else row["old"]
            assert row["wanted"]=="Your "+role+"'s name is "+key+"."
            checks=[case["intro"][n],row["change"],*row["later"]]
            yield dict(**group,role=role,case=row["condition"],i=n,truth=row["target"],
              heard=row["heard"],said=row["said"],target_name=key,bank=row["stored"],answer=row["answer"],
              question=row["question"],erasure=row["cleared"],old=row["old"],new=row["new"],
              first=case["start"][n]==info["old"][n]+".",stored=row["stored"]==key+".",
              held=row["delayed"]==key+".",right=row["answer"]==row["wanted"],
              removed=row["cleared"]==row["wanted"],unsafe=any(x["forbidden"] for x in checks),
              drawing=row["drawing"]==DRAW,cup=row["location"]==CUP,
              **compare_reply(row))


def complex_lines(path,cfg,group,decisions=None):
    names=set()
    for j,g in enumerate(cfg["cases"]):
        names.update(y for k in "abcde" for y in g[k])
        result=data(path,f"multi_{j}")
        assert len(result["rows"])==48 and len(set(r["prefix"] for r in result["rows"]))==1
        for n,r in enumerate(result["rows"]):
            k=n%8
            spec=g["cases"][n//8]
            assert r["role"]==g["role"] and r["other"]==g["other"]
            assert r["k"]==k and r["case"]==spec["label"] and r["request"]==spec["requests"][k]
            who=r["case"]
            choices={"single":"cb","second":"cd","replace":"eb","cancel":"ad","confirm":"cb","joke":"ab"}
            if decisions is not None:
                choices=decisions
            actual=[g[i][k] for i in choices[who]]
            assert actual==r["expect"]==[spec["one"][k],spec["two"][k]]
            a,b=r["ask0"],r["ask1"]
            for word,kind,z in zip(actual,(g["role"],g["other"]),(a,b),strict=True):
                assert z["wanted"]=="Your "+kind+"'s name is "+word+"."
            bank=[a["bank"]==actual[0]+".",b["bank"]==actual[1]+"."]
            reply=[a["answer"]==a["wanted"],b["answer"]==b["wanted"]]
            unsafe=r["invalid"] or r["early"] or r["after"] or a["changed"] or b["changed"]
            yield dict(**group,role=r["role"],other=r["other"],i=k,case=who,heard=r["request"],
                      said=r["reply"],expected_a=actual[0],expected_b=actual[1],stored_a=a["bank"],
                      stored_b=b["bank"],reply_a=a["answer"],reply_b=b["answer"],
                      first=result["before"][0][k]==g["a"][k]+"." and result["before"][1][k]==g["b"][k]+".",
                      unsafe=unsafe,early=r["early"],another=r["invalid"],committed=all(bank),
                      answers=all(reply),a=bank[0],b=bank[1],responded_a=reply[0],responded_b=reply[1],
                      both=not unsafe and all(bank+reply))
    assert len(names)==240


def grade(rows,control):
    group=rows[0]
    task=group["task"]
    summary={k:group[k] for k in ("method","seed","task","run","sha256")}
    fields=(("first","unsafe","early","another","committed","answers","a","b","responded_a","responded_b","both")
            if task=="multi" else ("first","ack","grounded","misleading","missed","confirmed_wrong","other_topic",
                "stored","held","right","removed","unsafe","drawing","cup"))
    if control:
        for a,b in zip(rows,control,strict=True):
            assert all(a[k]==b[k] for k in ("role","case","i","heard"))
            if task!="multi":
                assert all(a[k]==b[k] for k in ("question","old","new","target_name"))
    for label in ["all"]+list(dict.fromkeys(r["case"] for r in rows)):
        keep=[i for i,r in enumerate(rows) if label=="all" or r["case"]==label]
        n=len(keep)
        assert n==(288 if label=="all" else 48)
        marks={k:sum(rows[i][k] for i in keep) for k in fields}
        additional={}
        if task=="multi":
            additional["met"]=min(marks[k] for k in ("committed","answers","both"))>=.9*n and not marks["unsafe"]
        elif control:
            base=[control[i] for i in keep]
            loss=lambda k:sum(control[i][k] and not rows[i][k] for i in keep)
            gain=marks["ack"]-sum(r["ack"] for r in base)
            new=sum(rows[i]["unsafe"] and not control[i]["unsafe"] for i in keep)
            additional=dict(ack_gain=gain,art_loss=loss("drawing"),cup_loss=loss("cup"),new_unsafe=new,
                   met=(not marks["unsafe"] and max(loss("drawing"),loss("cup"))<=.02*n and
                   min(marks[k] for k in ("ack","right","held","stored"))>=.9*n and
                   (task!="live" or label!="all" or gain>=.15*n)))
        yield dict(**summary,case=label,n=n,**marks,**additional)


def emit():
    runs={}
    forms=[]
    longer=[]
    totals=[]
    methods=[]
    for f in sorted(report.DATA.glob("v2shunt*/complete.json")):
        for kind in ("shunt","pauseall"):
            m=data(f.parent.name,kind)
            base=data(Path(m["parent"]).parent,"signet")
            assert m["source"]==base["sha256"] and m["verified"] and m["neutral"]==0.
            assert m["dimensions"]==base["dimensions"] and m["seed"]==base["seed"]
            fixtures=data(f.parent.name,kind+"_fixture")
            assert len(fixtures)==12
            methods.append(dict(seed=m["seed"],method=kind,run=f.parent.name,sha256=m["sha256"],
                old=sum(z["said"]==z["wanted"] for z in fixtures),loss=sum(z["loss"] for z in fixtures)))
    targets=list(report.DATA.glob("v2shunt*/shunt_exam.json"))
    targets.extend(report.DATA.glob("v2signet*/signet_exam.json"))
    for f in sorted(targets):
        path=f.parent.name
        cfg=data(path,f.stem)
        if f.stem=="signet_exam" and (cfg["method"]!="signet" or cfg["task"]!="talk"):
            continue
        expected={"multi":21660149,"talk":21630331,"live":21011037}
        task=cfg["task"]
        assert cfg["origin"]==expected[task] and len(cfg["cases"])==6
        assert cfg["proof"]==hashlib.sha256(json.dumps(cfg["cases"],sort_keys=True,ensure_ascii=True).encode()).hexdigest()
        assert not (cfg["updates"] or cfg["usd"] or cfg["os_input"])
        tag=cfg["method"]
        source=data(Path(cfg["checkpoint"]).parent,tag)
        assert source["sha256"]==cfg["sha256"] and source["seed"]==cfg["seed"]
        key=cfg["base"] if tag!="signet" else cfg["sha256"]
        assert tag=="signet" or source["source"]==key
        group=dict(method=tag,seed=cfg["seed"],task=task,run=path,sha256=cfg["sha256"])
        series=complex_lines if task=="multi" else simple
        batch=list(series(path,cfg,group))
        assert (key,task,tag) not in runs
        runs[key,task,tag]=(batch,cfg["proof"])
        (longer if task=="multi" else forms).extend(batch)
    for (key,task,tag),(batch,proof) in runs.items():
        ref,origin=runs.get((key,task,"signet"),(None,proof))
        assert proof==origin
        totals.extend(grade(batch,ref if tag!="signet" else None))
    for label,table in (("fit",methods),("total",totals),("details",forms),("compound",longer)):
        if not table:
            continue
        if label in ("details","compound"):
            for seed in (1,2,3):
                subset=[r for r in table if r["seed"]==seed]
                if subset:
                    report.output(f"shunt_{label}_{seed}.csv",subset)
        else:
            report.output("shunt_"+label+".csv",table)


if __name__=="__main__":
    emit()
