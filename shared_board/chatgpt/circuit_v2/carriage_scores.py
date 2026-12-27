"""CARRIAGE. Reread task inputs, gradients, hashes, ratings and public points.
python -I -B carriage_scores.py INPUTS TRIALS
No story text is exported. A failed earlier treatment is never excluded.
"""
from pathlib import Path
from collections import defaultdict
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_read as r
from carriage_read import fit,c,w,rb,sources,t,prev,split
import test_carriage_public as test
import homeroom_scores as h
import report


def paired(d):
    first,last=[w.read(d/(phase+".json"))for phase in ("exam","repeat")]
    assert first["proof"]==last["proof"]
    return first["proof"],first["seconds"]+last["seconds"],max(first.get("high",0),last.get("high",0))


def check_model(out,d,i,a,ref):
    final=w.read(d/"fit.json")
    pre=w.read(d/"pre.json")
    spec=final["spec"]
    assert spec==pre["spec"] and w.stamp(spec)==ref["spec"]
    assert spec["code"]==fit.scripts()and spec["model"]==w.stamp(w.code())
    assert final["history"][:110]==pre["history"]and final["resumed"]==10
    assert final["combined"]==ref["whole"]and final["changed"]==ref["changed"]==w.digest(d/"changed.f32")
    assert ref["fit"]==w.digest(d/"fit.json")and ref["split"]==spec["arm"]==a
    assert spec["seed"]==ref["seed"]==i and spec["course"]["manifest"]==sources.COURSES[i-1]
    assert spec["course"]["exam"]==sources.PANEL and spec["fixed"]==ref["fixed"]
    assert d.joinpath("changed.f32").stat().st_size==4*w.CHANGE
    at=w.read(d/"step100.json")
    assert at["spec"]==ref["spec"]and at["history"]==w.stamp(pre["history"][:100])
    assert at["proof"]==pre["history"][99]["proof"]and len(at["file"])==64
    assert max(pre["peak"],final["peak"])<=fit.k.LIMIT
    assert final["history"][0]["proof"]!=final["history"][-1]["proof"]
    assert ref["parent"]==spec["source"]
    earlier=0
    if a=="before":
        assert spec["source"]==w.PARENTS[i-1]
    else:
        f,stamp=sources.cache.pin(out,"homeroom",i,"review")
        assert stamp==spec["source"]
        before=paired(f.parent)[0]
        assert before["ref"]["whole"]==stamp and before["ref"]["fit"]==w.digest(f.parent/"fit.json")
        assert before["ref"]["receipt"]==w.digest(f.parent/"return.json")
        assert before["ref"]["parent"]==w.PARENTS[i-1]
        earlier=int(before["result"]["delayed"]and before["panels"]["0"]["score"]["complete"]>=103)
    return final,pre,earlier,at


def old(tables,d,i,a,q,orig):
    x=q["prior"]
    assert x["ref"]==q["ref"] and q["layout"]==x["clock"]["layout"]
    h.code(x["scripts"])
    assert w.digest(d/"old.json")==x["old_file"]
    assert x["retained"]==r.blue.old.totals(w.read(d/"old.json"))
    fire=x["fire"]
    assert [fire["cases"],fire["noises"],fire["passed"]]==[orig["cases"],orig["rng"],orig["passed"]]
    assert w.digest(d/"voices.json")==fire["file"]and w.stamp(w.read(d/"voices.json"))==fire["contents"]
    assert r.s.totals(fire["items"])==fire["summary"]
    day,ex,rp=h.paired(d/f"ordinary{c.STEPS}_")
    assert day["deck"]==orig["deck"] and w.stamp(day)==x["ordinary_proof"]
    assert day["file"]==w.digest(d/f"ordinary{c.STEPS}_answers.json")
    assert day["summary"]["all"]==x["ordinary"]
    h.at(tables,i,a,x["ref"]["whole"],orig,fire["summary"],x["retained"],x["ordinary"],
         fire["items"],[w.digest(d/"exam.json"),w.digest(d/"repeat.json"),ex,rp],False)


def fitlog(tables,tag,train):
    assert train["total"]==len(train["history"])==len(train["durations"])==c.STEPS
    for j,point in enumerate(train["history"],1):
        assert point["step"]==j and fit.k.fade(j)==point["rate"]
        s,p,f,b=point["detail"]
        assert all(math.isfinite(n) for n in (s,p,f,b,point["loss"],point["norm"]))
        active=sum(point.get("grad",[]))
        assert active>0 if j in (1,100,110,c.STEPS)else active==0
        tables["steps"].append(dict(**tag,step=j,loss=point["loss"],norm=point["norm"],rate=point["rate"],
                      time=train["durations"][j-1],station=s,worker=p,writing=f,prior=b,
                      nonzero=active,tape=w.stamp(point["proof"])if "proof"in point else ""))


def grade(src,out,i,a,tables,orig):
    d=sources.location(out,i,a)
    q,seconds,heat=paired(d)
    ref=q["ref"]
    train,pre,earlier,restart=check_model(out,d,i,a,ref)
    tag=dict(seed=i,arm=a)
    fitlog(tables,tag,train)
    old(tables,d,i,a,q,orig)
    tok,mask,letters,views,labels=r.make_views(src,i)
    assert q["masks"]==w.stamp(mask.tolist()) and q["label"]==w.stamp(labels)
    assert q["rolls"]==r.r.freeze(r.r.rolls()) and q["questions"]==[c.TESTED,sources.PANEL]
    assert q["programs"]==r.scripts()
    ids=r.blue.b.encoder(src)
    answers=[letters[v]for v in t.labels("decay")[2]]
    for form in range(4):
        trial=q["panels"][str(form)]
        assert trial["question"]==t.c.seal(t.pack(ids,2,form))
        assert trial["score"]==prev.tr.test(trial["reply"],answers)
        tables["wording"].append(dict(**tag,form=form,**trial["score"],question=trial["question"],
                             replies=w.stamp(trial["reply"])))
    free={}
    for name in test.FORMATS:
        observed=q["groups"][name]
        p=d/(name+".json")
        assert w.digest(p)==observed["library"]and w.stamp(views[name])==observed["views"]
        lib=w.read(p)
        assert w.stamp(lib["free"])==observed["unassisted"]
        free[name]=lib["free"]
        vals=r.judge(name,lib,tok,mask,letters,q["panels"])
        assert observed["results"]==vals
        tables["visits"].extend(dict(**tag,format=name,**v)for v in vals)
    assert w.stamp(free)==q["free"]
    sp=train["spec"]
    item=sp["course"]
    tables["runs"].append(dict(**tag,parent=ref["parent"],whole=ref["whole"],fixed=ref["fixed"],
            source=ref["fit"],spec=ref["spec"],course=item["manifest"],chain=w.stamp(item["batches"]),
            patterns=w.stamp(views),rehearsal=item["review"],active=sp["train"],state=sp["state"],
            size=sp["size"],steps=train["total"],examples=item["examples"],turn1=item["tasks"][0],
            turn2=item["tasks"][1],turn3=item["tasks"][2],version=sp["version"],restart=restart["file"],
            changed=train["changed"],replay=w.stamp(train["history"][100:110]),resumed=train["resumed"],
            exam=w.digest(d/"exam.json"),repeat=w.digest(d/"repeat.json"),steps_eval=q["steps"],
            hot=max(train["high"],pre["high"],heat),peak=max(train["peak"],pre["peak"]),
            practice=pre["elapsed"]+train["elapsed"],update_seconds=sum(train["durations"]),evaluation=seconds,
            scripts=w.stamp(q["programs"]),qualified=earlier))


def emit(src,out):
    split(src,out)
    tables=defaultdict(list)
    for i in (1,2,3):
        orig=h.historic(src,i)
        h.at(tables,i,"baseline",orig["whole"],orig,orig["stories"],orig["old"],orig["ordinary"],
             orig["items"],orig["proofs"],False)
        for a in c.ARMS:
            if (sources.location(out,i,a)/"repeat.json").is_file():grade(src,out,i,a,tables,orig)
    assert tables["runs"]
    tables.update(test.derive(tables))
    for row in tables["writers"]:row.pop("integrated")
    for k,rows in tables.items():
        chunk=288 if k=="visits"else 512
        for j in range(0,len(rows),chunk):
            report.output(f"carriage_{k}_{j//chunk+1:03d}.csv",rows[j:j+chunk])
    for v in tables["transfer"]:print(v)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:]))
