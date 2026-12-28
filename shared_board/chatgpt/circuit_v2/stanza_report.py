"""STANZA. Validate replay, old decisions and practice receipts. Keep text private."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stanza_counts import verify,ALL,FIELDS,pin,total
from hallpassr_cases import verify as practice
from sluice_report import read,sha
from report import output


def training(d,i,a,env,details):
    header=dict(seed=i,arm=a)
    if a=="before":
        x=[dict(**header,j=0,block=0,right=0,prior=0,cost=0,norm=0,command=0,retention=0,guide=0,extra=0,local=0,
                model="none",optimizer="none",check="none")]
        return x,dict(course="none",lessons="none",unique=0,characters=0,words=0,adjust=0,replay=0,parentfile=env["source"],
                 start="none",end="none",at100="none",last="none",pre_ms=0,fit_ms=0,inputs="none")
    pre,end=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["i"]==i and cfg["arm"]==a and len(pre["records"])==110
    assert pre["records"]==end["records"][:110]and len(end["records"])==640
    assert env["core"]==pin(cfg["source"])and env["code"]["parent"]==pin(cfg["code"])
    assert env["source"]==end["mark"]["hash"]and cfg["deck"]==env["deck"]
    assert all(cfg[k]==v for k,v in details.items())
    for u,n in ((pre,100),(end,640)):assert sha(d/f"step{n}.pt")==u["mark"]["file"]
    curve=[]
    for r in end["records"]:
        u,v,w,t=r["pieces"]
        curve.append(dict(**header,j=r["j"],block=r["block"],right=r["right"],prior=r["prior"],
               cost=round(r["cost"]*1.e6),norm=round(r["norm"]*1.e6),
               command=round(u*1.e6),retention=round(v*1.e6),guide=round(w*1.e6),extra=round(t*1.e6),local=round(r["practice"]*1.e6),
               model=r.get("model","none"),optimizer=r.get("optimizer","none"),check=pin(r.get("miss",[]))))
    return curve,dict(**details,adjust=cfg["adjust"],replay=end["replay"],parentfile=cfg["basefile"],
               start=cfg["start"],end=curve[-1]["model"],at100=pre["mark"]["file"],last=end["mark"]["file"],
               pre_ms=round(1000*pre["seconds"]),fit_ms=round(1000*end["seconds"]),inputs=cfg["features"])


def report(h):
    table={k:[]for k in FIELDS}
    for i in (1,2,3):
        root=h/"v2stanza28"/str(i)
        if not all((root/a/"repeat.json").is_file()for a in ALL):continue
        notes=[None,*([practice(i)]*4)]
        for a,note in zip(ALL,notes,strict=True):
            d=root/a
            x,y=(read(d/(v+".json"))for v in ("exam","repeat"))
            z=x["proof"];cfg=z["cfg"]
            assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
            assert cfg["code"]["evaluator"]==sha(Path(__file__).resolve().with_name("stanza_run.py"))
            assert (cfg["seed"],cfg["arm"])==(i,a)
            log,meta=training(d,i,a,cfg,note)
            panel=[dict(seed=i,arm=a,**g)for g in z["data"]]
            table["items"].extend(panel)
            table["curve"].extend(log)
            table["runs"].append(dict(seed=i,arm=a,**meta,
              frozen=cfg["frozen"],code=pin(cfg["code"]),model=cfg["model"],parent=z["parent"],deck=cfg["deck"],
              cases=cfg["test"],curve=pin(log),items=pin(panel),exam=x["stamp"],repeat=sha(d/"repeat.json"),
              exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
    table.update(total(**table))
    for k,group in table.items():
        for j in range(0,len(group),512):output(f"stanza_{k}_{j//512+1:03d}.csv",group[j:j+512])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
