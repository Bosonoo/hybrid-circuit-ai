"""Read only complete, independently repeated MIDLINE fits. No generated text leaves the trials."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midline as m
import carriage_scores as first
from carriage_scores import fit,r,w,h,paired,report,split
import wayfarer_read as way
import test_midline_public as test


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
    assert a=="after"
    meta=spec["base_trace"]
    _,branch,f,stamp=m.prior(out,i,sources.a)
    assert meta["variant"]==sources.a and meta["branch"]==branch and stamp==meta["base"]
    assert meta["prepared"]==spec["source"]
    assert meta["original"]==w.PARENTS[i-1] and meta["learned"]!=meta["opening"]
    assert meta["trace"]==meta["opening"if sources.a=="reset"else "learned"]
    assert (meta["prepared"]==stamp)==(sources.a!="reset")
    before=paired(f.parent)[0]
    assert before["ref"]["whole"]==stamp and before["ref"]["fit"]==w.digest(f.parent/"fit.json")
    assert before["ref"]["receipt"]==w.digest(f.parent/"return.json")==meta["receipt"]
    assert before["ref"]["parent"]==w.PARENTS[i-1]
    earlier=int(before["result"]["delayed"]and before["panels"]["0"]["score"]["complete"]>=103)
    return final,pre,earlier,at


def more(src,out,i,a,t):
    d=m.destination(out,i,a)
    q=paired(d)[0]
    z=w.read(d/"forms_exam.json")
    assert z==w.read(d/"forms_repeat.json")
    assert z["proof"]==w.stamp(q)and z["whole"]==q["ref"]["whole"]
    ids=r.blue.b.encoder(src)
    _,_,letters,_,_=r.make_views(src,i)
    expected={"0":r.t.pack(ids,2,0),**dict(way.queries(ids))}
    view=z["panels"]
    assert z["pairs"]==way.score(view,letters)
    for row in z["pairs"]:
        key=str(row["form"])
        trial=view[key]
        if key in q["panels"]:assert trial==q["panels"][key]
        assert trial["question"]==r.t.c.seal(expected[key])
        assert trial["score"]["complete"]==row["correct"]
        tag=dict(seed=i,arm=a)
        lines=trial["reply"]
        assert len(lines)==114
        flags=[]
        for j,(line,v) in enumerate(zip(lines,r.t.labels("decay")[2],strict=True)):
            z1=way.test([line],[letters[v]])
            flags.append(str(z1["complete"]))
        assert flags.count("1")==row["correct"]
        t["more"].append(dict(**tag,**row,unconstrained=trial["score"]["raw"],
             replies=w.stamp(lines),question=trial["question"],passed="x"+"".join(flags)))
    g=w.read(d/"fit.json")["spec"]["base_trace"]
    t["lineage"].append(dict(seed=i,arm=a,**g,formfile=w.digest(d/"forms_exam.json"),
                   repeat=w.digest(d/"forms_repeat.json"),prior=w.stamp(q)))


def emit(src,out):
    global sources
    split(src,out)
    sources=m.Input(m.ARMS[0])
    m.install(sources)
    first.sources=sources
    first.check_model=check_model
    t=defaultdict(list)
    for i in (1,2,3):
        orig=h.historic(src,i)
        h.at(t,i,"baseline",orig["whole"],orig,orig["stories"],orig["old"],orig["ordinary"],
             orig["items"],orig["proofs"],False)
        for a in m.ARMS:
            d=m.destination(out,i,a)
            if not(d/"forms_repeat.json").is_file():continue
            sources.a=a
            temp=defaultdict(list)
            first.grade(src,out,i,"after",temp,orig)
            for key,rows in temp.items():
                for row in rows:
                    assert row["arm"]=="after"
                    row["arm"]=a
                    t[key].append(row)
            more(src,out,i,a,t)
    for row in t["writers"]:row.pop("integrated")
    assert t["runs"]
    t.update(test.derive(t))
    for k,rows in t.items():
        chunk=288 if k=="visits"else 512
        for j in range(0,len(rows),chunk):
            report.output(f"midline_{k}_{j//chunk+1:03d}.csv",rows[j:j+chunk])
    for row in t["decisions"]:print(row)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:]))
