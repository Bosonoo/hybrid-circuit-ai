"""STAGEBOX. Only verified forward and reverse runs. Keep actual replies local."""
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagebox_run as r
import stagebox_counts as checks
from stagebox_run import lab,ARMS,pin,sha,setup,cases,GROUPS
from pilothouse_report import utterance
from report import output


def summarise(i,c,j,z,blanks,task):
    assert z["intro"]["reply"]["state"]==z["start"]
    tags=dict(seed=i,course=c,j=j,start=z["start"],prefix=pin(z["intro"]),account=z["intro"]["query"])
    initiator=utterance(z["intro"])
    assert initiator["before"]=="origin"
    assert len(z["branches"])==12
    for f,name in enumerate(GROUPS):
        for n in range(4):
            b=z["branches"][4*f+n]
            record=b["reply"]
            item=utterance(record)
            assert item["request"]==pin(r.panel(i)[f][j][n])and item["before"]==tags["start"]
            words=set(re.findall("[a-z]+",record["reply"]["text"].lower()))
            bits={k:int(v.lower()in words)for k,v in zip(("tool","person","place"),task["role"],strict=True)}
            entry=blanks[f]["entries"][str(n)]
            observer={}
            for a in ARMS:
                for k,value in zip(("pick","gap","lead"),b["observer"][a],strict=True):observer[a+"_"+k]=value
                for k,value in zip(("alone","initial","base"),entry["votes"][a][j],strict=True):
                    observer[a+"_"+k]=value
            yield dict(**tags,family=name,n=n,prior=initiator["quiet"],intro_invalid=initiator["invalid"],
                **item,**bits,inputs=b["signals"],volts=b["volts"],neutral=entry["signals"],**observer)


def export(h,i,c,reverse):
    d=r.folder(h,i)
    check=lab.sealed(d/"check.json")["proof"][c]
    cfg=check["cfg"]
    assert r.sha(Path(r.__file__))==cfg["code"]and cfg["source"]==pin(lab.code())
    assert cfg["seed"]==i and cfg["course"]==c and cfg["lines"]==pin(r.panel(i))
    totals=[]
    for phase in (c,reverse):totals.append(lab.sealed(d/(phase+".json")))
    left,right=totals
    assert left==right and left["proof"]["cfg"]==cfg
    neutral=[]
    for f in range(3):
        u,v=[lab.sealed(d/f"{c}_blank_{f}_{k}.json")["proof"]for k in (0,1)]
        assert u==v and u["cfg"]==pin(cfg)and u["family"]==f
        neutral.append(u)
    assert left["proof"]["blank"]==pin(neutral)
    stamp=[];items=[]
    for j,task in enumerate(cases.play("direct")):
        a,b=[lab.sealed(r.file(d,c,j,q))for q in (False,True)]
        z=a["proof"]
        assert z==b["proof"]and z["cfg"]==pin(cfg)and z["j"]==j
        assert z["mark"]==sha(d/f"{c}_state{j}.pt")
        source=lab.sealed(lab.path(lab.folder(h,i),c,"joint",4*j))["proof"]
        assert source["actor"]==cfg["actor"]and source["package"]==cfg["package"]
        assert z["intro"]==source["value"]["history"][0]
        stamp.append((a["digest"],a["ms"],b["ms"]))
        items.extend(summarise(i,c,j,z,neutral,task))
    assert left["proof"]["parts"]==[k for k,_,_ in stamp]
    return dict(seed=i,course=c,actor=cfg["actor"],package=cfg["package"],code=pin(cfg),
        exam=sha(d/(c+".json")),repeat=sha(d/(reverse+".json")),stamp=left["digest"],
        readouts=cfg["readouts"],deck=cfg["deck"],basis=cfg["basis"],lines=cfg["lines"],
        capture_error_nano=check["error"],exam_ms=sum(x for _,x,_ in stamp),repeat_ms=sum(y for _,_,y in stamp),
        intro_quiet=sum(x["prior"]for x in items[::12]),items=pin(items)),items


def report(h):
    assert ARMS==checks.ARMS and GROUPS==checks.STYLES
    t=dict(runs=[],items=[])
    for i in (1,2,3):
        for rev,(c,again)in r.PHASES.items():
            if not again or not (h/"v2stagebox29"/str(i)/(rev+".json")).exists():continue
            run,items=export(h,i,c,rev)
            t["runs"].append(run)
            t["items"].extend(items)
    t.update(checks.total(t))
    for k,x in t.items():
        n=288 if k=="items"else 1024
        for j in range(0,len(x),n):output(f"stagebox_{k}_{j//n+1:03d}.csv",x[j:j+n])
        assert x==list(checks.rows(k,"stagebox"))
    checks.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
