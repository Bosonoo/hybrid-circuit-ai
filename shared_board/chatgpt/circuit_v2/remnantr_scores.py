"""Rebuild outcomes from immutable base and expanded-branch receipts. Never opens the live writer."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from remnantr_read import proof,code,folder,compare,fingerprints,ARMS
from briar_read import w,g,s,torch,Tokenizer,split,blue,k,d,displayed,tr,prev
from test_remnantr_public import recount
import report


def one(home,i,name,baseline,t,opt):
    root=folder(home,i,name)
    rec=proof(root)
    assert rec["ref"]==baseline["ref"] and rec["tests"]==d.EXAM==g.c.audit()
    assert baseline["ref"]["n"]==k.N and baseline["ref"]["split"]=="whole"
    assert baseline["ref"]["seed"]==i
    if name!="base":
        assert rec["mode"]==name and rec["intervention"]==code()
        assert rec["baseline"]==w.stamp(baseline)
    if name=="covered":compare(baseline,rec,folder(home,i,"base"),root)
    forms=[w.read(root/(q+".json"))for q in ("exam","repeat")]
    key=dict(seed=i,mode=name)
    tok,mask,ids=opt
    assert w.stamp(mask.tolist())==rec["mask"]
    old=w.read(root/"old.json")
    assert w.digest(root/"old.json")==rec["old_file"] and rec["retained"]==blue.old.totals(old)
    for q in old["old"]:
        t["prior"].append(dict(**key,task=q["task"],j=q["j"],exact=q["exact"],proof=w.stamp(q)))
    n=rec["ref"]["n"]
    regular=w.read(root/f"ordinary{n}_exam.json")["proof"]
    assert regular==w.read(root/f"ordinary{n}_repeat.json")["proof"]
    assert w.stamp(regular)==rec["daily"] and regular["whole"]==rec["ref"]["whole"]
    trace=root/f"ordinary{n}_answers.json"
    a=w.read(trace)
    assert w.digest(trace)==regular["file"] and w.stamp(a)==regular["history"]
    assert blue.totals(a)==regular["summary"]and regular["summary"]["all"]==rec["ordinary"]
    for j in range(16):
        for u,row in enumerate(a[str(j)]["rows"]):
            t["visits"].append(dict(**key,case=12*j+u,complete=row["complete"],unwanted=row["unwanted"],
                               exact=row["exact"],proof=w.stamp(row)))
    letters=prev.c.stations(ids)
    gold=[letters[v] for v in prev.c.labels("decay")[2]]
    assert tr.test(rec["route"]["observed"],gold)==rec["route"]["score"]
    for part in g.SETS:
        rx=rec["stories"][part]
        plans=displayed(part,ids)
        assert rx["passed"]==w.stamp(plans) and rx["rng"]==s.RANDOM
        path=root/(part+"_voices.json")
        answers=w.read(path)
        assert rx["contents"]==w.stamp(answers) and rx["file"]==w.digest(path)
        cases=g.mark(answers,part,plans,tok,mask)
        assert cases==rx["items"]and g.totals(cases)==rx["summary"]
        for case in cases:t["stories"].append(dict(**key,panel=part,**case))
    t["runs"].append(dict(**key,exam=w.digest(root/"exam.json"),repeat=w.digest(root/"repeat.json"),
                        seconds=sum(row["seconds"]for row in forms),heat=max(max(row["heat"])for row in forms),
                        peak=max(row.get("peak",-1)for row in forms),parameters=w.AMOUNT,state=rec.get("values",28197),
                        writer=rec["ref"]["whole"],responses=w.stamp(fingerprints(root,rec)),
                        scripts=w.stamp(rec.get("intervention",rec["scripts"])),ticks=rec["ticks"],
                        earlier=rec["ordinary"]["complete"],unwanted=rec["ordinary"]["unwanted"],
                        route=rec["route"]["score"]["complete"]))


def emit(home):
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=blue.b.encoder(home)
    t=defaultdict(list)
    for i in (1,2,3):
        if not all((folder(home,i,a)/"repeat.json").is_file() for a in ARMS):continue
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        baseline=proof(folder(home,i,"base"))
        for arm in ARMS:one(home,i,arm,baseline,t,(tok,mask,ids))
    t.update(recount(t))
    for key,values in t.items():
        for j in range(0,len(values),864):
            report.output(f"remnantr_{key}_{j//864+1:03d}.csv",values[j:j+864])
    for row in t["gate"]:print("REMNANTR",row)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(split(*map(Path,sys.argv[1:3])))
