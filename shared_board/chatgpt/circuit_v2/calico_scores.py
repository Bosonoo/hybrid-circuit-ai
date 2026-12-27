"""CALICO. Publish only scores, synthetic labels and hashes. Keep output text private."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from education_scores import has,indexed,w
from test_calico_public import grade
import calico_read as r


def collect(t,i,tok):
    root=Path(f"v2calico{i}")
    plan,key=indexed(root/"plan.json")
    assert plan["code"]==r.d.material()
    for k,v in plan["data"].items():assert w.digest(report.DATA/root/k)==v
    t["courses"].append(dict(plan=w.stamp(plan),file=key,**{k:plan[k]for k in
             ("seed","deck","old","alphabet","swatch","unique","skip","eligible","redraw","active","longest",
              "rehearsal","labels")},**plan["counts"],**{k.split(".")[0]:v for k,v in plan["data"].items()}))
    for a in ("parent",*r.c.MODES):
        target=root/a
        tag=dict(seed=i,arm=a)
        if a!="parent":
            if not has(target/"fit.json"):continue
            pre,early=indexed(target/"pre.json")
            fit,ref=indexed(target/"fit.json")
            args=fit["spec"]
            assert args==pre["spec"]and pre["history"]==fit["history"][:110]
            assert args["seed"]==i and args["arm"]==a and args["plan"]==w.stamp(plan)
            assert args["code"]=={k:w.digest(Path(__file__).with_name(k+".py"))for k in args["code"]}
            snaps={}
            for n in r.train.SAVES:
                mark,receipt=indexed(target/f"step{n}.json")
                assert mark["file"]==w.digest(report.DATA/target/f"step{n}.pt")
                assert mark["proof"]==fit["history"][n-1]["proof"]and mark["spec"]==w.stamp(args)
                snaps[f"step{n}"]=receipt
            t["training"].append(dict(**tag,**snaps,course=args["plan"],parent=args["parent"],config=w.stamp(args),
                early=early,trial=ref,pre_elapsed=pre["elapsed"],step_count=len(fit["history"]),
                swaps=min(q["checks"]["changed"]for q in (pre,fit)),
                maximum_error=max(q["checks"]["maximum"]for q in (pre,fit)),
                identical=min(q["checks"]["identical"]for q in (pre,fit)),**{k:fit[k]for k in
                    ("elapsed","combined","last","offset","end","peak","maximum","pause","waits","restored")}))
            for row in fit["history"]:
                t["curve"].append(dict(**tag,**{k:row[k]for k in
                      ("step","window","rate","labels","old_labels","loss","source","rehearsal","norm")},
                      receipt=w.stamp(row)))
        else:
            parent,ref=indexed(Path(f"v2blueleaf{i}")/"calibration.json")
        if not has(target/"exam.json"):continue
        fst,trial=indexed(target/"exam.json")
        p=fst["proof"]
        n=p["step"]
        assert p["code"]==r.code()and p["source"]==ref and p["seed"]==i and p["arm"]==a
        finished=int(has(target/"repeat.json"))
        t["attempts"].append(dict(**tag,replayed=finished,receipt=trial,elapsed=fst["seconds"],peak=fst["peak"]))
        if not finished:continue
        snd,rep=indexed(target/"repeat.json")
        assert snd["proof"]==p
        tape,fn=indexed(target/"outputs.json")
        assert p["file"]==fn and p["responses"]==w.stamp(tape)and p["schedule"]==w.stamp(plan)
        q,query=indexed(Path(f"v2seafoldcourse{i}")/"queries.json")
        assert w.stamp(q)==p["mask"] and p["input"]==w.stamp(list(r.prepare(i,r.b.encoder(report.DATA))))
        groups,flags=r.grade.check(tape["swatches"],tok,q["legal"],r.c.sw.tag(i,a,n))
        assert w.stamp(groups)==p["groups"]and w.stamp(flags)==p["flags"]
        assert p["counts"]==dict(r.c.sw.analyse(flags,r.c.sw.tag(i,a,n)))
        rows=r.grade_writing(tape["writing"],i,tok,q["legal"])
        assert w.stamp(rows)==p["actions"]
        assert r.r.totals(tape["older"])==p["legacy"]
        one,x=indexed(target/f"ordinary{n}_exam.json")
        two,y=indexed(target/f"ordinary{n}_repeat.json")
        ordinary,ff=indexed(target/f"ordinary{n}_answers.json")
        pr=one["proof"]
        assert pr==two["proof"]and w.stamp(pr)==p["daily"]and pr["whole"]==p["writer"]
        assert ff==pr["file"]and r.daily.totals(ordinary)==pr["summary"]
        checks=[]
        for j in range(16):
            for h,v in enumerate(ordinary[str(j)]["rows"]):
                checks.append(dict(**tag,case=j*12+h,**{k:v[k]for k in
                      ("kind","i","twin","attempts","first","exact","final","complete","failure","unwanted")}))
        data=dict(outcomes=flags,answers=[dict(**tag,**v)for v in rows],visits=checks,
                  retention=[dict(**tag,**z)for z in tape["older"]["old"]])
        for k,items in data.items():t[k]+=items
        t["runs"].append(dict(**tag,trial=trial,replay=rep,seconds=snd["seconds"],writer=p["writer"],
            plan=p["schedule"],source=ref,tape=fn,query=query,questions=p["input"],ordinary=x,again=y,
            ticks=p["calls"],calibration=p["calibration"],code=w.stamp(p["code"]),
            **{k:r.c.b.digest(v)for k,v in data.items()}))


def emit():
    t=defaultdict(list)
    tok=r.Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):collect(t,i,tok)
    grade(t)
    for name,group in t.items():
        for j in range(0,len(group),768):
            report.output(f"calico_{name}_{1+j//768:03d}.csv",group[j:j+768])
    print("CALICO",len(t["courses"]),len(t["training"]),len(t["runs"]))
