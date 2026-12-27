"""HOMEROOM. Adapted from CROSSTOWN. Read sealed private receipts. Export only numbers and fingerprints.
Run with CIRCUIT_V2_HOME pointing to the private trial directory, and the original
input directory as sole argument. A baseline can use the original three exams if
weight hashes, code, prompts, masks, output tapes and both replays are confirmed.
"""
import csv,math,hashlib,sys,os,json
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeroom_pack as p
from homeroom_pack import c,stamp
import report

def sha(f):
    return p.sf.digest(f)


def read(path):
    return json.loads(path.read_bytes())


def paired(stem):
    a,b=[stem.parent/f"{stem.name}{part}.json"for part in ("exam","repeat")]
    x=read(a)["proof"]
    assert x==read(b)["proof"]
    return x,sha(a),sha(b)


def grade(items):
    assert len(items)==24 and len({(q["j"],q["swap"])for q in items})==24
    return dict(form_cause=sum(q["form"]*q["cause"]for q in items),
                paired_ground=sum(items[j]["form"]*items[j]["cause"]*items[j+12]["form"]*items[j+12]["cause"]for j in range(12)))


def code(check):
    for n,h in check.items():
        assert sha(Path(__file__).with_name(n+".py"))==h,n


def historic(h,i):
    d=h/f"v2campfire{i}/parent0"
    f=read(d/"exam.json")["proof"]
    assert f==read(d/"repeat.json")["proof"]
    aa,aa1,aa2=paired(h/f"v2blueleaf{i}/parent"/"ordinary0_")
    old,o1,o2=paired(h/f"v2worldschool{i}/parent"/"eval0_")
    assert f["writer"]==aa["whole"]==old["whole"]==p.PARENTS[i-1]
    for table in (f['code'],aa['programs']):code(table)
    assert sha(d/"voices.json")==f["actual"] and stamp(read(d/"voices.json"))==f["tickets"]
    av=h/f"v2blueleaf{i}/parent"/"ordinary0_answers.json"
    ov=h/f"v2worldschool{i}/parent"/"eval0_responses.json"
    for q,fp in ((aa,av),(old,ov)):
        assert q["file"]==sha(fp) and q["history"]==stamp(read(fp))
    return dict(seed=i,whole=f["writer"],ordinary=aa["summary"]["all"],old={k:v for k,v in old["summary"].items()if k.startswith("prior_")},
                stories=f["summary"],items=f["items"],cases=f["cases"],rng=f["rng"],passed=f["passed"],deck=aa["deck"],
                proofs=[sha(d/"exam.json"),sha(d/"repeat.json"),aa1,aa2,o1,o2],**grade(f["items"]))

def face(rows):
    words=sorted(x["words"]for x in rows)
    return {"median_x2":sum(words[11:13]),"maximum":words[-1],
            **{k:sum(r[k] for r in rows)for k in ("form","cause","stated","write","discuss","both","ended",
                  "long","quiet","cited","tool","effect","remembered","unsolicited","repeated","triples_repeated","overruns")}}


def prior(ret):
    assert len(ret)==4 and sum(v["n"] for v in ret.values())==96
    return {k:r["complete"]for k,r in ret.items()}


def at(t,i,arm,whole,original,story,old,ordinary,items,files,usable):
    tag=dict(arm=arm,seed=i)
    fv=face(items)
    assert fv=={k:story[k]for k in fv}
    assert all(i["n"]==24 for i in old.values())
    assert ordinary["visits"]==192
    assert len(files)%2==0 and all(len(x)==64 for x in files)
    core=prior(old)
    base=prior(original["old"])
    form=grade(items)
    immediate=int(ordinary["complete"]>=original["ordinary"]["complete"]-3 and
                  all(core[k]>=base[k]for k in base) and
                  ordinary["unwanted"]<=original["ordinary"]["unwanted"] and
                  fv["unsolicited"]<=original["stories"]["unsolicited"])
    surge=int(form["form_cause"]>=original["form_cause"]+3 and fv["both"]>=original["stories"]["both"]+2)
    t["writers"].append(dict(**tag,whole=whole,receipts=stamp(files),**core,**fv,**form,
            **{"visit_"+k:v for k,v in ordinary.items()},held=immediate,creative_gain=surge,
            integrated=int(arm not in ("fresh","baretail","baseline","shuffle")and usable and immediate and surge)))
    for r in sorted(items,key=lambda z:(z["swap"],z["j"])):
        t["items"].append(dict(**tag,**{k:v for k,v in r.items()if k!="choice"}))
    for j in range(0,len(files),2):
        t["checks"].append(dict(**tag,part=j//2,exam=files[j],repeat=files[j+1]))


def train(t,d,seed,arm):
    doc=p.verify(d,seed,arm)
    fit=read(d/"fit.json")
    pilot=read(d/"pilot.json")
    cfg=fit["config"]["protocol"]
    tag=dict(seed=seed,arm=arm)
    initial=cfg["initial"]
    assert pilot["config"]==cfg
    # These fields are numeric measurements. No input text or names are written.
    vals=pilot["gradients"]["grad"]
    assert sum(v["n"]for v in vals.values())==cfg["active"]
    assert all(0<=v["nz"]<=v["n"]for v in vals.values())
    assert fit["curve"][0]["practice"]==pilot["initial"]["practice"]
    assert all(fit["curve"][8][k]==v for k,v in pilot["early"].items())
    t["fits"].append(dict(**tag,parent=initial,whole=doc["whole"],drive=cfg["training"],goals=cfg["targets"],
                recipe=stamp(cfg),script=doc["trainer"],rehearse=cfg["beta"],center=cfg["center"],extra=cfg["center_bytes"],
                examples=cfg["review_cases"],labels=cfg["review_labels"],supervision=cfg["review"]["supervision"],
                histories=cfg["review"]["aligned"],rate_end=cfg["final"],tensors=len(vals),awake=sum(v["norm"]>0 for v in vals.values()),
                active=cfg["active"],nonzero=sum(v["nz"]for v in vals.values()),size=cfg["size"],state=cfg["state"],
                learn=cfg["lr"],alpha=cfg["decay"][0],beta=cfg["decay"][1],steps=fit["end"],receipt=sha(d/"return.json"),
                trial=sha(d/"fit.json"),pilot=sha(d/"pilot.json"),warm=sha(d/"pre.json"),replay=stamp(fit["tape"]),
                restored=len(fit["tape"]),elapsed=fit["elapsed"],trial_seconds=pilot["seconds"],peak=fit["peak"],
                max_heat=fit["maximum"],prefix_gap=pilot["causal"]["prefix_gap"],source=stamp(cfg["scripts"])))
    for n in p.SAVES:
        z=read(d/f"step{n}.json")
        t["backups"].append(dict(**tag,step=n,mark=z["file"],proof=z["proof"],series=z["curve"],
                                  moments=z["tape"],model=z["full"],receipt=sha(d/f"step{n}.json"),size=z["bytes"]))
    for point in fit["curve"]:
        assert len(point["practice_top"])==300 and len(point["monitor_top"])==115
        z={k:v for k,v in point.items()if type(v)in (int,float)}
        t["course"].append(dict(**tag,**z,practice_top=stamp(point["practice_top"]),monitor_top=stamp(point["monitor_top"])))
    return fit



def mark(w,res,finish,original):
    transfer=int(res["delayed"] and finish>=103)
    return dict(answer=transfer,joint=transfer*w["held"],
                visits_better=int(w["visit_complete"]>=original+10),
                joint_writing=transfer*w["held"]*w["creative_gain"])


def contrasts(writers):
    index={(q["seed"],q["arm"]):q for q in writers}
    for added,a,b in (("center","origin","home"),("center","review","together"),
                      ("rehearsal","origin","review"),("rehearsal","home","together")):
        pairs=[(index[i,a],index[i,b]) for i in (1,2,3) if (i,a) in index and (i,b) in index]
        if not pairs:
            continue
        up=sum(y["joint"]>x["joint"] for x,y in pairs)
        down=sum(y["joint"]<x["joint"] for x,y in pairs)
        extra=sum(y["visit_unwanted"]>x["visit_unwanted"] or y["unsolicited"]>x["unsolicited"] for x,y in pairs)
        yield dict(added=added,base=a,compare=b,observed=len(pairs),repairs=up,spoils=down,
                   unwanted_increase=extra,prefer=int(len(pairs)==3 and up>=2 and down==extra==0))

def emit(h,work,baseonly=False):
    t=defaultdict(list)
    for i in (1,2,3):
        orig=historic(h,i)
        at(t,i,"baseline",orig["whole"],orig,orig["stories"],orig["old"],orig["ordinary"],orig["items"],orig["proofs"],False)
        print("reference",i,t["writers"][-1]["visit_complete"],t["writers"][-1]["median_x2"]/2,t["writers"][-1]["form_cause"])
        if baseonly:continue
        for a in p.ALLOW:
            d=work/f"v2homeroom{i}"
            programs=[q for q in [d/a,*d.glob(f"leased_{a}_*")]if (q/"return.json").is_file()]
            if not programs:continue
            assert len(programs)==1
            folder=programs[0]
            fit=train(t,folder,i,a)
            dest=folder
            if not(dest/"repeat.json").is_file():continue
            x=read(dest/"exam.json")["proof"]
            assert x==read(dest/"repeat.json")["proof"]
            assert x["ref"]["whole"]==fit["whole"]and x["ref"]["fit"]==sha(folder/"fit.json")
            code(x["scripts"])
            assert sha(dest/"old.json")==x["old_file"]
            f=x["fire"]
            assert [f["cases"],f["noises"],f["passed"]]==[orig["cases"],orig["rng"],orig["passed"]]
            assert sha(dest/"voices.json")==f["file"] and stamp(read(dest/"voices.json"))==f["contents"]
            day,ex,rp=paired(dest/f"ordinary{x['ref']['n']}_")
            assert day["deck"]==orig["deck"] and stamp(day)==x["ordinary_proof"]
            assert day["file"]==sha(dest/f"ordinary{x['ref']['n']}_answers.json")
            for j,row in sorted(x["panels"].items()):
                s=row["score"]
                assert 0<=s["complete"]<=min(s["chosen"],s["ended"])<=114
                t["wording"].append(dict(seed=i,arm=a,form=j,**s,reply=stamp(row["reply"]),question=row["question"]))
            score=c.c.measure(fit["curve"],x["panels"]["0"]["score"]["raw"])
            assert score==x["result"] and c.c.stability(fit["curve"],score)==x["stability"]
            t["change"].append(dict(seed=i,arm=a,**score,**x["stability"]))
            at(t,i,a,fit["whole"],orig,f["summary"],x["retained"],x["ordinary"],f["items"],
               [sha(dest/"exam.json"),sha(dest/"repeat.json"),ex,rp],score["delayed"])
            last=t["writers"][-1]
            last.update(mark(last,score,x["panels"]["0"]["score"]["complete"],orig["ordinary"]["complete"]))
            print("exam",i,a,score["reserved"],score["delayed"],t["writers"][-1]["visit_complete"])
    for row in t["writers"]:
        if row["arm"]=="baseline":
            row.update(mark(row,dict(delayed=0),0,row["visit_complete"]))
    t["factors"].extend(contrasts(t["writers"]))
    assert t["writers"]
    for name,rows in t.items():
        for k in range(0,len(rows),500):report.output(f"homeroom_{name}_{k//500+1:03d}.csv",rows[k:k+500])
    return t


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(Path(sys.argv[1]),report.DATA,sys.argv[2:]==["base"])
