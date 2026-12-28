"""RECASTR. Verify all four conditions and both orders before extracting scores."""
from pathlib import Path
import hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recastr_counts import ALL,ARMS,PANELS,STEPS,TRIALS,pin,total,verify,TABLES
from report import output


def sha(p):
    assert p.resolve()==p and p.is_file()
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    assert p.resolve()==p and p.is_file()
    return json.loads(p.read_bytes())


def training(d,i,a,z):
    names=("n","valid","pad","open","choice","query","linked","posted","live")
    head=dict(seed=i,arm=a)
    ref=z["cfg"]
    prior=ref["source"]["reader"]
    if a=="actual":
        log=[dict(**head,j=0,examples="none",**{k:0 for k in names},loss=0,norm=0,goal=0,
                  model=prior,optimizer="none",active="none")]
        return log,dict(replay=0,adjust=0,first=prior,course="none",at100="none",pre="none",
                  before_ms=0,fit_ms=0,train="none")
    pre,end=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=end["cfg"]
    assert pre["cfg"]==cfg
    assert pin(cfg["code"])==ref["code"]["practice"]
    assert cfg["source"]==ref["source"]and cfg["arm"]==a and cfg["i"]==i and cfg["start"]==prior
    assert cfg["steps"]==len(end["rows"])==STEPS and pre["rows"]==end["rows"][:110]
    assert cfg["locked"]==ref["locked"]
    for v,n in ((pre,100),(end,STEPS)):assert v["mark"]["file"]==sha(d/f"step{n}.pt")
    assert end["mark"]["file"]==ref["file"]and end["rows"][-1]["model"]==ref["model"]
    log=[]
    for r in end["rows"]:
        log.append(dict(**head,j=r["j"],examples=r["examples"],**{k:r[k]for k in names},
            loss=round(r["loss"]*1.e6),norm=round(r["norm"]*1.e6),goal=round(r["seen"]*1.e6),
            model=r.get("model","none"),optimizer=r.get("optimizer","none"),active=pin(r.get("active",[]))))
    return log,dict(replay=end["replay"],adjust=cfg["adjust"],first=cfg["start"],course=cfg["course"],
             at100=log[99]["model"],pre=pre["mark"]["file"],before_ms=round(1000*pre["seconds"]),
             fit_ms=round(1000*end["seconds"]),train=pin(end))


def report(h):
    table={k:[]for k in TABLES}
    base=Path(__file__).resolve().parent
    for i in (1,2,3):
        root=h/"v2recastr28"/str(i)
        if not all((root/a/"repeat.json").is_file()for a in ALL):continue
        for a in ALL:
            d=root/a
            x,y=(read(d/(v+".json"))for v in ("exam","repeat"))
            z=x["proof"];cfg=z["cfg"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert (cfg["seed"],cfg["arm"])==(i,a)and cfg["code"]["reading"]==sha(base/"recastr_run.py")
            steps,meta=training(d,i,a,z)
            data=dict(steps=steps,items=[],prior=[],previous=[],challenge=[])
            header=dict(seed=i,arm=a)
            jobs=[(p,j)for p in PANELS for j in range(48,96,12)]
            for (p,j),g in zip(jobs,z["cases"],strict=True):
                for k,v in enumerate(g["records"],j):
                    data["items"].append(dict(**header,panel=p,j=k,proof=pin(g),**v))
            tests=[(p,j)for p in TRIALS for j in range(0,96,24)]
            for (p,j),g in zip(tests,z["ordinary"],strict=True):
                assert len(g["data"])==24
                for k,v in enumerate(g["data"],j):
                    assert v["panel"]==p and v["group"]==k//4
                    data["prior"].append(dict(**header,**v))
            for col,name in (("previous","earlier"),("challenge","challenge")):
                data[col]=[dict(**header,**v)for v in z[name]]
            for col,values in data.items():table[col].extend(values)
            table["runs"].append(dict(**header,**meta,model=cfg["model"],locked=cfg["locked"],source=pin(cfg["source"]),
                deck=cfg["deck"],regular=cfg["regular"],parent=cfg["file"],code=pin(cfg["code"]),exam=x["stamp"],
                repeat=sha(d/"repeat.json"),exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                **{k:pin(v)for k,v in data.items()}))
    table.update(total(**table))
    for key,group in table.items():
        for n in range(0,len(group),480):output(f"recastr_{key}_{n//480+1:03d}.csv",group[n:n+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
