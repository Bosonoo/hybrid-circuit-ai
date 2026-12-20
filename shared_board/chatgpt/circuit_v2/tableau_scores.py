"""Reapply each attempted event in the simulator and audit group-level decisions."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from tableau_world import groups,stamp,cast,Response,atlas,VARIANTS,BLANK,BATCH,STEPS,LIMIT
from tableau_train import slug,sources
from tableau_run import code,mark,outcome


def reenact(row,film,letters,d,v,role):
    assert row["role"]==role and row["variant"]==v
    assert mark(film.tobytes())==row["trace"] and film.shape==(row["ticks"],3)
    assert len(film)<=LIMIT+8
    s=Response(letters,d,role)
    assert mark(s.frame().tobytes())==row["input"]
    after=post=0
    for act in film:
        if s.done:
            after+=1
            post+=int(np.any(act))
        s.step(act)
    truth=mark(code(cast(d,v,role)).tobytes())
    assert row["expected"]==truth
    assert row["out"]==mark(code(s.send).tobytes())
    assert row["guessed"]==(row["predicted"]==truth)
    assert row["delivered"]==(s.done and row["predicted"]==row["out"])
    assert row["right"]==(s.done and row["out"]==truth)
    assert row["post"]==post and row["after"]==after
    assert row["proposed"]==s.attempts and row["applied"]==s.applied and row["dropped"]==s.dropped
    assert row["wrong"]==s.wrong_field and row["held"]==s.down and row["pending"]==len(s.pending)
    assert row["missed"]==s.missed and row["submit"]==s.submit and row["early"]==s.early
    quiet=not (post or s.down or s.pending or s.wrong_field or s.missed or s.early or s.double or s.text!=s.send)
    valid=bool(s.done and after==8 and quiet and s.dropped==int(d["drop"]) and
               s.attempts==s.applied==5+int(d["drop"]) and s.submit==1)
    assert row["clean"]==valid
    assert row["passed"]==(valid and row["guessed"] and row["right"] and row["read"] and row["delivered"])


def check_group(folder,tag,d,fitted,letters,source):
    stem=d["condition"]+str(d["group"])
    label=folder/(stem+".json")
    if not (report.DATA/label).exists():
        return
    doc=report.read(label)
    assert doc["fit"]==fitted["sha256"] and doc["arm"]==tag and doc["scene"]==stamp(d)
    assert doc["program"]==source
    path=report.DATA/folder/(stem+".npz")
    assert mark(path.read_bytes())==doc["trace"]
    a=doc["trials"]
    b=doc["takes"]
    tests=doc["tests"]
    assert len(a)==15 and len(b)==3 and len(tests)==18
    assert b[0]["start"]!=b[1]["start"] and b[0]["end"]==b[1]["end"]
    assert b[0]["start"]==b[2]["start"] and b[0]["end"]!=b[2]["end"]
    with np.load(path,allow_pickle=False) as tape:
        for j,v in enumerate(VARIANTS):
            row=b[j]
            assert row["variant"]==v and row["action"]==mark(tape[v].tobytes())
            assert row["ticks"]+BLANK==len(tape[v]) and row["still"]==(not tape[v].any())
            assert row["repeated"]==(row["commits"]!=[2,d["first"]+d["frames"]+1])
            for role in range(5):
                trial=a[5*j+role]
                assert trial["input"]==a[role]["input"]
                reenact(trial,tape[v+str(role)],letters,d,v,role)
            pieces=tests[j*6:j*6+6]
            assert {r["check"] for r in pieces}=={"normal","first","last","fixed","exchange","erase"}
            for r in pieces:
                assert r["variant"]==v and 0<=r["right"]<=5 and r["targets"]==2 and r["untouched"]==3
                assert 0<=r["changed"]<=2 and r["changed"]<=r["donor"]
    assert outcome(b,a)==doc["passed"]
    return doc


def panel(records):
    rows=[r for b in records for r in b["trials"]]
    movies=[r for b in records for r in b["takes"]]
    stats={k:sum(q[k] for q in rows) for k in ("read","guessed","right","delivered","clean","passed",
           "done","proposed","applied","dropped","retries","early","pending","wrong","post","held","missed")}
    stats["contacts_changed"]=sum(q["change_on_query"]>0 for q in rows)
    stats["max_write"]=max(q["change_on_query"] for q in rows)
    stats["groups"]=len(records)
    stats["whole"]=sum(d["passed"] for d in records)
    stats["answers"]=len(rows)
    for group,roles in (("giver",(0,2)),("recipient",(1,3)),("keeper",(4,))):
        stats[group]=sum(v["passed"] for v in rows if v["role"] in roles)
    for q in ("first","last","normal","fixed","erase","exchange"):
        part=[r for d in records for r in d["tests"] if r["check"]==q]
        stats[q]=sum(r["right"] for r in part)
        if q=="exchange":
            stats["adopted"]=sum(r["changed"] for r in part)
            stats["other"]=sum(r["donor"] for r in part)
            stats["targets"]=sum(r["targets"] for r in part)
    stats.update(still=all(b["still"] for b in movies),blank=all(b["held"] for b in movies),
                 wrong_writes=sum(b["repeated"] for b in movies))
    if len(records)==12:
        stats["qualified"]=bool(stats["still"] and stats["blank"] and not stats["wrong_writes"] and
                    stats["whole"]>=10 and stats["passed"]>=171 and stats["clean"]==180 and
                    stats["delivered"]>=178)
    return stats


def collect():
    ready=[]
    for i in (1,2,3):
        for clock in (True,False):
            for form in ("PD4","GP4"):
                arm=slug(form,clock,i)
                folder=Path("v2tableau"+arm)
                if (report.DATA/folder/"fit.json").exists():
                    ready.append((i,clock,form,arm,folder))
    return ready


def emit():
    queue=collect()
    if not queue:
        return
    glyphs,s=atlas(report.DATA)
    codehash=mark(Path(__file__).with_name("tableau_run.py").read_bytes())
    tables=defaultdict(list)
    controls={}
    study=list(groups())
    same={}
    for i,clock,form,arm,folder in queue:
        meta=dict(arm=arm,seed=i,form=form,clock=clock)
        fit=report.read(folder/"fit.json")
        setup=report.read(folder/"settings.json")
        assert all(fit[k]==v for k,v in setup.items())
        assert fit["worlds"]==stamp(study) and fit["code"]==sources()
        assert fit["alphabet"]==s and fit["seed"]==i and fit["form"]==form and fit["clock"]==clock
        assert fit["examples"]==BATCH*STEPS and fit["curve"][-1]["step"]==STEPS
        assert sum(p["n"] for p in fit["curve"])==STEPS
        assert same.setdefault(i,fit["practice"])==fit["practice"]
        assert all(math.isfinite(t["loss"]) and 0<=t["correct"]<=t["n"]*BATCH for t in fit["curve"])
        assert mark((report.DATA/folder/"light.npz").read_bytes())==fit["sha256"]
        m={k:v for k,v in fit.items() if k not in ("code","curve","surfaces")}
        m.update({"code_"+k:v for k,v in fit["code"].items()})
        m.update({"input_"+str(k):v for k,v in enumerate(fit["surfaces"])})
        tables["fits"].append(dict(arm=arm,**m))
        tables["curve"].extend(dict(arm=arm,**t) for t in fit["curve"])
        reports=[]
        for d in study:
            val=check_group(folder,arm,d,fit,glyphs,codehash)
            if val is None:
                continue
            reports.append(val)
            for key in ("takes","tests","trials"):
                if key=="trials":
                    file_name=key+str(i)
                else:
                    file_name=key
                tables[file_name].extend(dict(arm=arm,**r) for r in val[key])
            tables["groups"].append(dict(arm=arm,condition=d["condition"],group=d["group"],
                         passed=val["passed"],time=val["duration"],scene=val["scene"],
                         trace=val["trace"],program=codehash))
        panels={}
        for k in ("familiar","transfer"):
            r=[a for a in reports if a["takes"][0]["condition"]==k]
            if r:
                stats=panel(r)
                tables["panels"].append(dict(**meta,condition=k,**stats))
                if len(r)==12:
                    panels[k]=stats
        if not (report.DATA/folder/"scores.json").exists():
            continue
        check=report.read(folder/"scores.json")
        assert check["groups"]==stamp(study) and len(reports)==len(study)==24 and check["program"]==codehash
        assert check["answers"]==[d["passed"] for d in reports] and check["weights"]==fit["sha256"]
        assert check["hand"]["sight"]==fit["lens"] and check["arm"]==arm
        old=check["earlier"]
        assert old["n"]==120 and old["identical"]
        result=dict(**meta,**old,**check["hand"],familiar=panels["familiar"]["whole"],
                    transfer=panels["transfer"]["whole"],
                    passed=old["identical"] and all(q["qualified"] for q in panels.values()))
        controls[i,form,clock]=result
        tables["decisions"].append(result)
    for (i,form,c),item in controls.items():
        r=controls.get((i,form,False))
        if c and r:
            assert item["proposals"]==r["proposals"]
            tables["effects"].append(dict(seed=i,form=form,
              familiar=item["familiar"]-r["familiar"],transfer=item["transfer"]-r["transfer"]))
    for name,rows in tables.items():
        if rows:
            report.output("tableau_"+name+".csv",rows)
    print("TABLEAU",len(queue),"fits",len(tables["groups"]),"groups",len(tables["decisions"]),"decisions")


if __name__=="__main__":
    emit()
