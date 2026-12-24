"""WAYBILL. Publish only scores, synthetic labels and hashes. Keep output text private."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from education_scores import has,indexed,w
from test_waybill_public import grade
import waybill_read as r


def collect(t,i,tok):
    root=Path(f"v2waybill{i}")
    plan,key=indexed(root/"plan.json")
    assert plan["code"]==r.d.material()
    for k,v in plan["data"].items():assert w.digest(report.DATA/root/k)==v
    t["courses"].append(dict(plan=w.stamp(plan),file=key,**{k:plan[k]for k in
             ("seed","deck","old","alphabet","real","possible","unique","paragraphs","active","longest",
              "rehearsal","labels","input")},**{k.split(".")[0]:v for k,v in plan["data"].items()}))
    for a in ("parent","short","linked"):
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
                early=early,trial=ref,pre_elapsed=pre["elapsed"],**{k:fit[k]for k in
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
        assert p["code"]==r.code()and p["source"]==ref and p["seed"]==i and p["arm"]==a
        finished=int(has(target/"repeat.json"))
        t["attempts"].append(dict(**tag,replayed=finished,receipt=trial,elapsed=fst["seconds"],peak=fst["peak"]))
        if not finished:continue
        snd,rep=indexed(target/"repeat.json")
        assert snd["proof"]==p
        tape,fn=indexed(target/"outputs.json")
        assert p["file"]==fn and p["responses"]==w.stamp(tape)
        q,query=indexed(Path(f"v2seafoldcourse{i}")/"queries.json")
        assert w.stamp(q)==p["mask"]
        legal=r.torch.tensor(q["legal"],dtype=r.torch.bool)
        rows=r.grade(tape["tapes"],plan,tok,legal)
        assert rows==p["items"] and p["schedule"]==w.stamp(plan)
        assert r.r.totals(tape["older"])==p["legacy"]
        t["runs"].append(dict(**tag,trial=trial,replay=rep,seconds=snd["seconds"],writer=p["writer"],
            plan=p["schedule"],source=ref,answers=fn,query=query,questions=p["questions"],
            ticks=p["calls"],calibration=p["calibration"],code=w.stamp(p["code"])))
        t["visits"].extend(dict(**tag,**row)for row in rows)
        t["retention"].extend(dict(**tag,**z)for z in tape["older"]["old"])
        for panel,v in sorted(p["legacy"].items()):
            t["prior"].append(dict(**tag,panel=panel,**v))


def emit():
    t=defaultdict(list)
    tok=r.Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):collect(t,i,tok)
    grade(t)
    for name,group in t.items():
        for j in range(0,len(group),600):
            report.output(f"waybill_{name}_{1+j//600:03d}.csv",group[j:j+600])
    print("WAYBILL",len(t["courses"]),len(t["training"]),len(t["runs"]))
