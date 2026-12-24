"""Rebuild paired education outcomes from the published, answer-free tables."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import sys
import re
import math

M=Path(__file__).resolve().parent/"metrics"
KINDS=("draft","parcel","verbs","intent","supply")
BLUE=("instruction_following","chat")


def table(k):
    v=[]
    for f in sorted(M.glob("education_"+k+"_*.csv")):
        with f.open(encoding="utf8",newline="")as g:
            for row in csv.DictReader(g):
                v.append({k:(int(x)if re.fullmatch("-?[0-9]{1,16}",x)else x)for k,x in row.items()if x!=""})
    return v


def key(r):
    return r["seed"],r["arm"],r["step"]


def pull(rows):
    group=defaultdict(list)
    for row in rows:group[key(row)].append(row)
    return group


def alone(a,b):
    assert set(a)==set(b) and set(a.values())<={0,1}and set(b.values())<={0,1}
    new=sum(b.values())
    base=sum(a.values())
    repaired=sum(b[k]and not a[k]for k in a)
    spoiled=sum(a[k]and not b[k]for k in a)
    assert new-base==repaired-spoiled
    return dict(before=base,after=new,delta=new-base,repaired=repaired,spoiled=spoiled,n=len(a))


def scores(sets,trials):
    by={}
    for k,rows in sets.items():
        group=defaultdict(dict)
        assert len(rows)in (48,864)
        for z in rows:
            s=z["labels"][1:]
            assert int(z["final"])==int(s[-1]) and s.count("1")==z["right"]
            assert int("0"not in s)==z["complete"] and len(s)==z["attempts"]
            assert z["closed"]<=len(s) and z["unwanted"]<=z["silence"]
            idx=z["case"]
            group["visits"][idx]=z["complete"]
            group["ends"][idx]=z["final"]
            if z["key"]=="legacy"and z["mode"]=="return":
                for tag in ("job","hello","name","event","role","tool","signal","structure","rigorous","ordered","complete"):
                    group["delayed_"+tag][idx]=z[tag]
        if len(rows)==48:continue
        assert len(group["delayed_event"])==48
        assert len(group["visits"])==864
        assert len({(z["family"],z["twin"])for z in rows if z["key"]!="legacy"})==720
        q=defaultdict(list)
        for z in rows:
            if z["key"]in KINDS:
                ref=(z["key"],z["mode"],z["j"])
                q[ref].append(z)
        for ref,twins in q.items():
            assert len(twins)==2 and {z["twin"]for z in twins}=={0,1}
            success=int(all(z["complete"]for z in twins))
            group["all_pairs"][ref]=success
            group["draft_pairs"if ref[0]=="draft"else "reason_pairs"][ref]=success
        assert len(group["reason_pairs"])==288 and len(group["draft_pairs"])==72
        for z in trials[k]:group["prior_"+z["task"]][z["j"]]=z["exact"]
        assert len(trials[k])==96
        by[k]=group
    return by


def language(replies):
    by={}
    for k,rows in replies.items():
        c=defaultdict(dict)
        visits=defaultdict(list)
        for z in rows:
            q=(z["case"],z["turn"])
            visits[z["case"]].append(z)
            c["ordinary"][q]=z["exact"]
            assert not z["quiet"]or z["exact"]+z["unwanted"]==1
            if z["last"]:c["last"][z["case"]]=z["exact"]
            if not z["quiet"]:c["speech"][q]=z["exact"]
            if z["quiet"]:c["silent"][q]=z["exact"]
        assert len(c["ordinary"])==384 and len(c["last"])==len(visits)==192 and len(c["silent"])==84
        pairs=defaultdict(list)
        for j,run in visits.items():
            assert sum(z["last"]for z in run)==1
            c["whole"][j]=int(all(z["exact"]for z in run))
            z=run[0]
            pairs[z["subject"],z["pair"]].append(c["whole"][j])
        assert len(pairs)==96 and all(len(v)==2 for v in pairs.values())
        c["twins"]={k:int(all(v))for k,v in pairs.items()}
        by[k]=c
    return by


def paired(t):
    sets=pull(t["items"])
    by=scores(sets,pull(t["old"]))
    com=language(pull(t["replies"]))
    losses={}
    for row in t["guided"]:losses[key(row)]=float(row["nll"])
    for k,c in sorted(by.items()):
        seed,a,step=k
        if a=="parent":continue
        controls=["parent"]
        if a in ("many","varied"):controls.append("repeat")
        if a=="varied":controls.append("many")
        if a in BLUE and (k not in com or (seed,"parent",0)not in com):continue
        for control in controls:
            base=(seed,control,0 if control=="parent"else 1000)
            if base not in by:continue
            h=dict(seed=seed,arm=a,step=step,against=control)
            changes={}
            for u,v in [(by[base],c)]+([(com[base],com[k])] if a in BLUE else []):
                assert u.keys()==v.keys()
                for label in sorted(u):
                    row=alone(u[label],v[label])
                    t["changes"].append(dict(**h,task=label,**row))
                    changes[label]=row["delta"]
            drop=min(changes[q]for q in changes if q.startswith("prior_"))
            delta=sum(v["unwanted"]for v in sets[k])-sum(v["unwanted"]for v in sets[base])
            guard=int(delta<=0 and changes.get("silent",0)>=0)
            school=changes["reason_pairs"]
            prose=changes["delayed_event"]
            history=changes["delayed_complete"]
            loss=int(a in BLUE and losses[k]<=.95*losses[seed,a,0])
            short=changes.get("last",0)
            qualified=int(guard and drop>=0 and prose>=4 and history>=2 and
                          ((loss and short>=20)if a in BLUE else school>=29))
            t["decision"].append(dict(**h,exact_more=short,good_nll=loss,more_pairs=school,
                more_events=prose,more_visits=history,lowest_prior=drop,
                more_unwanted=delta,more_short_unwanted=-changes.get("silent",0),pairwise_gate=qualified))


def check():
    assert not sys.flags.optimize
    a=defaultdict(list)
    for k in ("items","old","replies","guided"):a[k]=table(k)
    paired(a)
    for k in ("decision","changes"):assert a[k]==table(k),k
    lesson=table("courses")
    assert len(lesson)==9
    ledger=table("balance")
    assert len(ledger)==540
    for i in range(1,4):
        records=[x for x in lesson if x["seed"]==i]
        for k in ("blocks","active","targets","old"):assert len({x[k]for x in records})==1
        assert len({x["first"]for x in records})==2
        for arm in ("repeat","many","varied"):
            ref,=[q for q in records if q["arm"]==arm]
            rows=[q for q in ledger if q["seed"]==i and q["arm"]==arm]
            assert sum(q["labels"]for q in rows)==ref["targets"]and sum(q["active"]for q in rows)==ref["active"]
    for q in table("sources"):
        assert q["scanned"]==sum(r["count"]for r in table("intake")if r["arm"]==q["arm"]and r["phase"]=="screening")
        assert q["eligible"]==sum(q[x]for x in ("dev","sealed","train","excluded_prompts","other_file"))
        assert q["dev_used"]==192
    for q in table("stream"):
        assert float(q["reset"])==float(q["final"])==0 and q["no_future_effect"]==q["no_label_effect"]=="True"
    for q in table("progress"):
        arm=q["arm"]
        sub=[x for x in table("curve")if x["seed"]==q["seed"] and x["arm"]==arm]
        assert sum(x["labels"]for x in sub)==q["labels"]
        assert sum(x["used"]for x in sub)==q["updates"]
        assert sum(x["last"]-x["first"]+1 for x in sub)==q["windows"]
    for x in table("guided"):assert math.isfinite(float(x["nll"])) and x["correct"]<=x["labels"]
    for row in table("restarts"):
        assert row["check"]in ("pending",row["first"])
    by=pull(a["items"])
    assert {key(z)for z in table("exams")}==set(by)
    for k,v in pull(a["replies"]).items():
        total,=[z for z in table("ordinary")if key(z)==k and z["subject"]=="all"]
        for field in ("exact","unwanted","blocked","limit","length","quiet"):
            assert sum(z[field]for z in v)==total[field]
        assert sum(z["exact"]for z in v if z["last"])==total["final"]
    for k,batch in pull(table("panels")).items():
        for r in batch:
            panel=r["panel"]
            if panel.startswith("prior_"):continue
            cases=[v for v in by[k]if v["key"]+"_"+v["mode"]==panel]
            assert len(cases)==r["n"]
            for field in ("final","complete","event","right","unwanted","role","name"):
                assert sum(v.get(field,0)for v in cases)==r[field]
    print("EDUCATION",len(by),"story suites",len(a["replies"]),"turns",len(a["decision"]),"decisions")


if __name__=="__main__":check()
