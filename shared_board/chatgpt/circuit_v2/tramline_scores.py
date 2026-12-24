"""TRAMLINE. Export grades on the invented stop task and retention counts only."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import tramline_read as r
from tramline_read import w,torch,c
import education_scores as old
from education_scores import indexed,has
from test_tramline_public import check


def letters(top,alphabet):
    # No actual language choices outside the artificial alphabet are exported.
    return c.code("".join(chr(97+alphabet.index(i))if i in alphabet else "x"if i==-1 else "y"for i in top))


def step_table(t,tag,rows,alphabet):
    for z in rows:
        row={k:v for k,v in z.items()if not k.endswith("_top")}
        for name in ("practice","monitor"):
            row[name+"_code"]=letters(z[name+"_top"],alphabet)
        t["steps"].append(dict(**tag,**row))


def visit(t,seed,arm):
    loc=c.directory(Path(),seed,arm)
    if not has(loc/"pilot.json"):return
    pilot,ph=indexed(loc/"pilot.json")
    cfg=pilot["config"]
    tag=dict(seed=seed,arm=arm)
    assert cfg["seed"]==seed and cfg["arm"]==arm and cfg["deck"]==c.DECK
    assert cfg["parent"]==w.PARENTS[seed-1]and cfg["model"]==w.stamp(w.code())
    for k,v in cfg["programs"].items():assert w.digest(Path(__file__).with_name(k+".py"))==v
    ids=r.t.b.encoder(report.DATA)
    abc=c.stations(ids)
    assert cfg["alphabet"]==c.c.seal(abc)
    v=pilot["verification"]
    t["probes"].append(dict(**tag,file=ph,config=w.stamp(cfg),parent=cfg["parent"],total=cfg["size"],
             trained=cfg["last"],states=cfg["state"],deck=c.DECK,rate=cfg["rate"],decay=cfg["decay"],
             code=w.stamp(cfg["programs"]),input=cfg["input"],labels=cfg["target"],
             gap=v["prefix_gap"],disagree=v["disagree"],distinct=sum(v["distinct"]),full=v["full"],
             gradient=v["gradient"],next_state=v["next"],altered=v["alternative"],
             **{k:pilot[k]for k in ("peak","top","permit","seconds","setup","steps","projected")}))
    marks=[]
    for j in c.SAVES:
        rec=loc/f"step{j}.json"
        if not has(rec):break
        z,h=indexed(rec)
        assert z["step"]==j and z["config"]==w.stamp(cfg)
        assert z["file"]==w.digest(report.DATA/loc/f"step{j}.pt")
        marks.append(z)
        t["snapshots"].append(dict(**tag,receipt=h,**z))
    if not marks:return
    if not has(loc/"fit.json"):
        z=marks[-1]
        local=torch.load(report.DATA/loc/("step%d.pt"%z["step"]),map_location="cpu",weights_only=True)
        assert local["method"]==cfg and z["curve"]==w.stamp(local["curve"])
        step_table(t,tag,local["curve"],abc)
        t["partial"].append(dict(**tag,last=z["step"],receipt=z["file"]))
        return
    fit,h=indexed(loc/"fit.json")
    pre,g=indexed(loc/"pre.json")
    assert fit["config"]==pre["config"]==cfg and fit["pilot"]==pre["pilot"]==ph
    assert fit["tape"]==pre["tape"] and len(fit["tape"])==10
    assert fit["curve"][:5]==pre["curve"] and fit["end"]==c.c.TOTAL
    assert fit["last"]==marks[-1]["trained"]and fit["offset"]>=100
    for q in marks:
        assert q["curve"]==w.stamp(fit["curve"][:1+q["step"]//c.SAMPLES])
    for j,name in ((0,"zero"),(8,"final")):
        assert all(fit["curve"][j][k]==v for k,v in pilot[name].items())
    step_table(t,tag,fit["curve"],abc)
    flags=[has(loc/f"{k}.json")for k in ("exam","repeat")]
    ref=indexed(loc/"exam.json")if flags[0]else (None,"pending")
    new=indexed(loc/"repeat.json")if flags[1]else (None,"pending")
    t["trials"].append(dict(**tag,file=h,pre=g,end=fit["end"],elapsed=fit["elapsed"],peak=fit["peak"],
                  top=fit["top"],trained=fit["last"],whole=fit["whole"],anchor=cfg["parent"],restarted=10,
                  trace=w.stamp(fit["tape"]),exam=ref[1],repeat=new[1],replayed=int(all(flags)),
                  exam_seconds=ref[0]["seconds"]if ref[0]else -1,second_seconds=new[0]["seconds"]if new[0]else -1))
    if not all(flags):return
    v=ref[0]["proof"]
    assert v==new[0]["proof"]and v["ref"]["fit"]==h and v["ref"]["whole"]==fit["whole"]
    assert v["ref"]["file"]==marks[-1]["file"]
    for k,digest in v["scripts"].items():assert w.digest(Path(__file__).with_name(k+".py"))==digest
    for k in range(4):
        a=v["stages"][str(k)]
        assert a["question"]==c.c.seal(c.pack(ids,2,k))
        assert r.test(a["reply"],[abc[y]for y in c.labels(arm)[2]])==a["score"]
        free,chosen,end=zip(*[(-1 if ut else u,-1 if at else g,"x"if st else "y"if s==3 else "n")
                         for u,ut,g,at,s,st in a["reply"]],strict=True)
        t["forms"].append(dict(**tag,form=k,prompt=a["question"],trace=w.stamp(a["reply"]),
                        unmasked=letters(free,abc),masked=letters(chosen,abc),
                        stops=c.code("".join(end)),**a["score"]))
    assert v["result"]==c.c.measure(fit["curve"],v["stages"]["0"]["score"]["raw"])
    z,g=indexed(loc/"old.json")
    assert g==v["old_file"]and v["retained"]==r.b.old.totals(z)
    for item in z["old"]:t["old"].append(dict(**tag,**item))
    old.daily(t,loc,seed,arm,c.c.TOTAL,fit["whole"])
    assert all(t["shortexam"][-1][k]==vv for k,vv in tag.items())
    rec=next(x for x in reversed(t["ordinary"])if x["subject"]=="all")
    assert all(rec[k]==value for k,value in v["ordinary"].items())


def emit():
    t=defaultdict(list)
    for arm in c.ARMS:
        for seed in (1,2,3):visit(t,seed,arm)
    check(t)
    for name,rows in t.items():
        for j in range(0,len(rows),480):
            report.output(f"tramline_{name}_{1+j//480:03d}.csv",rows[j:j+480])
    print("TRAMLINE",len(t["probes"]),len(t["steps"]),t["endpoints"],t["decisions"])
