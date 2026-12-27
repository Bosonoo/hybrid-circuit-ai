"""FOOTBRIDGE. Cross-check both replays against inherited evidence and normal scoring.
python -I -B footbridge_scores.py INPUTS TRIALS
"""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import footbridge as study
from footbridge import o,m,teach
import test_footbridge_public as check
import milepost_scores as previous
from milepost_scores import first,ms,h,w,r,report,split


def small(t,d,root,i,a):
    tag=dict(seed=i,arm=a)
    old=w.read(root/"trips_exam.json")["proof"]
    assert old==w.read(root/"trips_repeat.json")["proof"]
    owner=ms.paired(root)[0]["ref"]
    assert old["writer"]==owner["whole"]
    x,y=[w.read(d/(k+".json"))for k in ("smoke","again")]
    q=x["proof"]
    ref=q["ref"]
    assert q==y["proof"]and q["code"]==r.scripts() and q["seed"]==i and q["arm"]==a
    assert old["alphabet"]==q["alphabet"] and q["source"]==w.stamp(old) and old["mask"]==q["mask"]
    assert ref["active"]==teach.COUNT and ref["parent"]==owner["whole"]
    fit=w.read(d/"fit.json")
    assert fit["whole"]==ref["whole"] and w.digest(d/"fit.json")==ref["fit"]
    spec=fit["spec"]
    z=fit["part"]
    assert spec["code"]==q["code"] and spec["parent"]==owner and spec["source"]==q["source"]
    assert spec["mode"]==z["mode"]==a and spec["seed"]==i and ref["spec"]==w.stamp(spec)
    assert z["reader"]==w.stamp(old["alphabet"])
    assert z["weights"]==ref["changed"]==w.digest(d/"parts.f32") and (d/"parts.f32").stat().st_size==4*teach.COUNT
    assert z["calibration"]["distinct"]==253
    assert len(z["station"])==len(set(z["station"]))==23 and z["piece"]not in z["station"]
    meta=dict(z["metrics"])
    pivots=meta.pop("pivots")
    assert len(set(pivots))==z["n"]==len(pivots)==teach.N and all(0<=v<128 for v in pivots)
    t["fits"].append(dict(**tag,writer=ref["whole"],parent=ref["parent"],size=52464160,state=28197,
        active=z["active"],source=q["source"],script=w.stamp(q["code"]),file=ref["fit"],spec=ref["spec"],
        weights=z["weights"],controller=w.stamp(owner),read=w.stamp(z["calibration"]),letters=w.stamp(z["station"]),
        cases=q["cases"],proof=w.stamp(q),smoke=w.digest(d/"smoke.json"),again=w.digest(d/"again.json"),
        pivots=w.stamp(pivots),count=len(pivots),contact=z["piece"],ticks=q["ticks"],
        max=max(x["heat"],y["heat"]),peak=max(x["peak"],y["peak"]),seconds=x["seconds"]+y["seconds"],
        **meta,**fit["check"]))
    for j,((u,v),line)in enumerate(zip(o.cases(),q["records"],strict=True)):
        start,_,mid=study.study.visit.UNSEEN[u]
        end=study.study.visit.UNSEEN[v][2]
        scores={}
        for k in ("first","live","take","there","swap0","swap1"):
            item=line[k]
            assert len(item)==6 and all(item[l]in (0,1)for l in (1,3,5))
            assert all(0<=item[l]<4096 for l in (0,2,4))
            scores[k]=o.parse(item,q["alphabet"])
        t["choices"].append(dict(**tag,j=j,a=u,b=v,start=start,middle=mid,end=end,
                          **scores,saved=line["saved"],record=w.stamp(line)))


def verify_parent(out,d,i,a,current):
    """Only the named parent has an optimizer. Its steps are linked unmodified."""
    root=study.study.dest(out,i,"named")
    original=ms.paired(root)[0]["ref"]
    assert current["whole"]==w.read(d/"fit.json")["whole"]
    assert current["fit"]==w.digest(d/"fit.json")and current["parent"]==original["whole"]
    assert current["changed"]==w.digest(d/"parts.f32")and current["fixed"]==original["fixed"]
    return ms.check_model(out,root,i,a,original)


def full(t,src,out,i,a,d,orig):
    temp=defaultdict(list)
    first.grade(src,out,i,"after",temp,orig)
    old=m.destination
    try:
        m.destination=lambda out,i,a:d
        ms.more(src,out,i,"after",temp)
    finally:m.destination=old
    previous.parse(src,out,i,"named",d,temp)
    # Use the trained parent's learning curve only once, in milepost_steps.
    run,=temp["runs"]
    row,=[q for q in t["fits"]if q["seed"]==i and q["arm"]==a]
    assert row["writer"]==run["whole"] and row["parent"]==run["parent"] and row["file"]==run["source"]
    assert temp["lineage"][0]["prepared"]==w.read(d/"fit.json")["spec"]["parent"]["parent"]
    run.update(named=run["parent"],parent=temp["lineage"][0]["prepared"],adapted=teach.COUNT,parts=row["weights"])
    del temp["steps"]
    for key,rows in temp.items():
        for q in rows:
            assert q["arm"]in ("named","after")
            t[key].append(dict(q,arm=a))


def main(src,out):
    split(src,out)
    adapter=study.Input(teach.ARMS[0])
    ms.sources=first.sources=adapter
    study.study.install(adapter)
    r.scripts=study.code(r)
    first.check_model=verify_parent
    t=defaultdict(list)
    for i in (1,2,3):
        orig=None
        parent=study.study.dest(out,i,"named")
        for a in study.ARMS:
            d=study.path(out,i,a)
            if not (d/"again.json").is_file():continue
            adapter.change=a
            small(t,d,parent,i,a)
            if not (d/"trips_repeat.json").is_file():continue
            if orig is None:
                orig=h.historic(src,i)
                h.at(t,i,"baseline",orig["whole"],orig,orig["stories"],orig["old"],orig["ordinary"],
                     orig["items"],orig["proofs"],False)
            full(t,src,out,i,a,d,orig)
    result=check.summary(t)
    if t["runs"]:
        for row in t["writers"]:row.pop("integrated")
        check.all_tests(t,result,check.prior.rows("steps","milepost"))
    t.update(result)
    for name,rows in t.items():
        size={"choices":270,"visits":288,"fresh":234,"onward":270}.get(name,512)
        for j in range(0,len(rows),size):
            report.output(f"footbridge_{name}_{j//size+1:03d}.csv",rows[j:j+size])
    for line in t["threshold"]:print(line)
    for line in t["decision"]:print(line)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(*map(Path,sys.argv[1:3]))
