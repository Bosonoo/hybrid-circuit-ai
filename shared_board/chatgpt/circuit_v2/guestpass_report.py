"""GUESTPASS. Release aggregate measurements, scalar trials and fingerprints."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestpass_counts as audit
from guestpass_measure import scripts,fit,c,pin,read,sha,dest
from report import output


def report(home):
    tables={k:[]for k in audit.TABLES}
    for i in (1,2,3):
        _,stamp=fit.parent(home,i)
        d=dest(home,i)
        one,two=[read(d/(r+".json"))for r in ("exam","repeat")]
        data=one["proof"]
        assert data==two["proof"]and pin(data)==one["stamp"]==two["stamp"]
        assert data["seed"]==i and data["deck"]==fit.DECK and data["scripts"]==scripts()
        assert data["source"]==stamp
        for a in c.ARMS:
            net,f=fit.load(home,i,a,stamp)
            key=fit.fingerprint(net.state_dict())
            assert data["keys"][a]==key
            cfg=f["cfg"]
            scale=lambda x:round(1.e9*x)
            lod=[dict(seed=i,arm=a,step=q["step"],batch=q["batch"],found=q["found"],extra=q["extra"],
                    model=q.get("model","skip"),optimizer=q.get("optimizer","skip"),
                    loss=scale(q["loss"]),grad=scale(q["grad"]),feedback=scale(q["feedback"]))for q in f["log"]]
            tables["fits"].append(dict(seed=i,arm=a,code=pin(cfg["scripts"]),source=pin(stamp),
                initial=cfg["initial"],course=cfg["lesson"],size=cfg["size"],model=key,
                rate=round(1.e6*cfg["rate"]),receipt=sha(d/a/"fit.json"),replay=f["replay"],trace=pin(lod),
                final=f["mark"]["file"],ms=round(f["seconds"]*1000),config=pin(cfg)))
            tables["steps"].extend(lod)
        tables["runs"].append(dict(seed=i,deck=data["deck"],source=pin(stamp),**stamp,**data["keys"],
            scripts=pin(scripts()),test=one["stamp"],second=sha(d/"repeat.json"),
            ms=round(one["seconds"]*1000),reverse=round(two["seconds"]*1000),items=pin(data["items"])))
        tables["items"].extend(data["items"])
    tables.update(audit.total(**tables))
    for k,v in tables.items():
        for j in range(0,len(v),384):output(f"guestpass_{k}_{j//384+1:03d}.csv",v[j:j+384])
    audit.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
