"""Read only evidence from the two original joint exams in a deployment pack.

Use an existing, independently generated day and dark simulator deck as a
control. Recompute release differences on this side. Never load weights or
run executable content received from a worker.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import import_panel as ip
from import_panel import gate
import regression_scores
import report


def name(seed,exam):
    gate(type(seed)==int and seed in (1,2,3) and exam in ("streams","full"))
    return f"v2greetverify{seed}{exam}"


def read(path):
    return json.loads(path.read_bytes(),object_pairs_hook=ip.single)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(a,b):
    gate(type(a) in (int,float) and type(b) in (int,float) and
         math.isclose(a,b,abs_tol=1.e-10,rel_tol=1.e-11))


def expected(x,values):
    n=len(values)
    total=sum(values)
    gate(n>0 and x["ok"]==total and x["n"]==n)
    near(x["pct"],100.*total/n)


def measured_motion(rows):
    # evaluate.py only adds this pair when there is a start and arrival.
    # A very short path can still have an undefined shape.
    values=[]
    for r in rows:
        gate(("motion" in r)==("latency" in r))
        if "motion" in r:
            gate(type(r["latency"]) is int and r["latency"]>=0)
        if r.get("motion") is not None:
            gate(isinstance(r["motion"],dict) and set(r["motion"])=={"bell","leap","jerk","secondary"})
            values.append(r["motion"])
    return values


def verify_hand(d,reference,theme):
    gate(set(d)==set(reference) and d["theme"]==theme and d["mode"]=="learned")
    gate(d["decks"]==reference["decks"] and d["elapsed"]>0)
    rows=d["rows"]
    gate(len(rows)==len(reference["rows"])==2400)
    carry={}
    for r,b in zip(rows,reference["rows"],strict=True):
        gate(set(r)-{"motion","latency"}==set(b)-{"motion","latency"})
        for k in ("lane","segment","index","kind","theme","low","width","at","desired"):
            gate(r[k]==b[k])
        prev=b["start"] if r["segment"]==0 else carry[r["lane"]]
        gate(r["start"]==prev and type(r["hit"])==bool)
        carry[r["lane"]]=r["end"]
        if r["hit"]:
            gate(1<=r["arrival"]<=100 and r["best_error"]<=1.50001)
        gate(r["failure"] in (None,"find","start","brake","reach"))
        gate(r["hit"]==(r["best_error"]<=1.5))
        gate((r["failure"] is None)==(r["hit"] and r["hold"]<=1.))
    s=d["summary"]
    for c,key in enumerate(("ordinary","faint")):
        for phase in ("cold","later"):
            expected(s[key+"_"+phase],[r["hit"] for r in rows if r["kind"]==phase and r["low"]==c])
    expected(s["quiet"],[r["before"]==0 for r in rows if r["kind"]=="later"])
    expected(s["hits"],[r["hit"] for r in rows])
    near(s["median_hold"],statistics.median(r["hold"] for r in rows))
    near(s["mean_overshoot"],statistics.fmean(r["overshoot"] for r in rows))
    m=measured_motion(rows)
    gate(len(m)==s["motion_n"] and len(m)>0)
    for k in ("bell","leap","jerk","secondary"):
        near(s[k],statistics.fmean(r[k] for r in m))
    gate(s["applied_buttons"]==sum(r["applied_buttons"] for r in rows))
    return regression_scores.verify_hand(d)


def difference(observed,reference,lead=""):
    gaps={}
    for k,v in observed.items():
        gate(k in reference)
        if k.startswith("n_") or k=="bits":
            continue
        baseline=reference[k]
        if isinstance(v,dict):
            gaps.update(difference(v,baseline,lead+k+"/"))
        elif type(v) in (int,float) and type(baseline) in (int,float):
            gaps[lead+k]=round(v-baseline,4)
    return gaps


def legacy(d,prior):
    gate(set(d)=={"difference","minimum","elapsed","measured","release"})
    gate(d["release"]==prior and d["elapsed"]>0)
    gate(set(d["measured"])==set(prior))
    scores=difference(d["measured"],prior)
    gate(len(scores)>=40 and scores==d["difference"] and min(scores.values())==d["minimum"])
    return dict(minimum=min(scores.values()),n=len(scores),loss=sum(v< -2 for v in scores.values()))


def material(folder,seed):
    bench="src/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench"
    anchor=folder/"eval"/"pack.json"
    header=read(folder/"summary.json")["header"]
    gate(header==digest(anchor))
    data=read(anchor)
    gate(data["model"]=="greet" and seed in data["seeds"])
    members=data["files"]
    sources={k.split("/")[-1]:v for k,v in members.items() if
             k.startswith("src/shared_board/chatgpt/circuit_v2/") and k.endswith(".py")}
    pt=f"v2greet{seed}/deploy.pt"
    parent=read((report.DATA/pt).parent/"greet.json")
    gate(parent["verified"] and parent["checkpoint"]==pt and
         members["data/"+pt]==digest(report.DATA/pt)==parent["sha256"])
    ref=f"{bench}/results/circuit_v1/run3/CFB_s{seed}.json"
    gate(digest(folder/"eval"/ref)==members[ref])
    return pt,sources,read(folder/"eval"/ref),header


def metric_keys(x):
    keys=set()
    if isinstance(x,dict):
        for k,v in x.items():
            keys.add(k)
            keys.update(metric_keys(v))
    return keys


def examine(package,seed,exam,raw,commit=False):
    dest=name(seed,exam)
    gate(re.fullmatch("v2pack[a-z0-9]+",package) and __debug__)
    pt,sources,ref,header=material(report.DATA/package,seed)
    extra=set()
    if exam=="full":
        extra=metric_keys(read(report.DATA/"v2dockverify3full"/"retention.json")["bench"])
    q=ip.read_only(raw,extra)
    settings=dict(seed=seed,sources=sources,checkpoint=pt,stage="rehearse_greet",
         architecture="Salute",sensor="DeskEye",gap=1,rival=False,disconnect=False,device="cuda",
         tasks=[exam],os_input=False)
    gate(q["settings"]==settings)
    outcome={}
    if exam=="streams":
        gate(set(q)=={"settings","learned_0","learned_1","digest"})
        gate(q["digest"]==dict(learned=[q[f"learned_{i}"]["summary"] for i in (0,1)]))
        for i in (0,1):
            label=f"learned_{i}"
            old=read(report.DATA/"v2dockverify3streams"/(label+".json"))
            outcome[label]=verify_hand(q[label],old,i)
    else:
        gate(set(q)=={"settings","retention"})
        d=q["retention"]
        bench=d["bench"]
        gate(d==dict(**settings,arm="full",hold=True,impedance=True,bench=bench))
        gate(set(bench)=={"fresh","long"})
        for label in ("fresh","long"):
            outcome[label]=legacy(bench[label],ref[label])
    if commit:
        path=report.DATA/dest
        gate(not path.exists() and not path.is_symlink() and path.resolve().parent==report.DATA.resolve())
        path.mkdir()
        receipt=dict(package=header,evidence=hashlib.sha256(raw).hexdigest(),
              source="isolated evaluation",os_input=False,accounting="separate worker ledger")
        for k,x in [("receipt",receipt),*q.items()]:
            with (path/(k+".json")).open("x",encoding="utf8") as f:
                json.dump(x,f,allow_nan=False)
    return outcome
