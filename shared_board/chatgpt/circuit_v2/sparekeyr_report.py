"""SPAREKEYR. Accept only paired baseline and independent reverse replays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sparekeyr_counts as check
from sparekeyr_run import (learn,fit,place,code,pin,read,sha,ARMS,fingerprint,cases,c,old)
from report import output


def report(h):
    assert ARMS==check.ARMS
    table={k:[]for k in check.FIELDS}
    for i in (1,2,3):
        if not all((place(h,i,a)/"repeat.json").exists()for a in ARMS):continue
        original,ref=old.start(h,i)
        start=fingerprint(original.state_dict())
        for a in ARMS:
            d=place(h,i,a)
            x,y=(read(d/f"{p}.json")for p in ("exam","repeat"))
            z=x["proof"];cfg=z["cfg"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert cfg["i"]==i and cfg["arm"]==a and cfg["scripts"]==code()
            assert cfg["pairs"]==cases.audit()and cfg["deck"]==c.validate()and cfg["source"]==ref["cfg"]["source"]
            tag=dict(seed=i,arm=a)
            if a=="control":
                snap=ref["mark"]["file"]
                meta=dict(steps=0,adjust=0,replay=0,fit_ms=0,fit="none",pilot="none",course="none",features="none")
                net=original
                curve=[]
            else:
                net,t=learn.load(h,i,a)
                config=t["cfg"]
                assert config["start"]==start and config["origin"]==ref["mark"]["file"]
                assert config["course"]==learn.PINS[i-1][learn.ORDERS.index(a.split("_")[1])]
                snap=t["mark"]["file"]
                meta=dict(steps=learn.STEPS,adjust=config["adjust"],replay=t["replay"],fit_ms=round(t["seconds"]*1000),
                          fit=sha(d/"fit.json"),pilot=sha(d/"pre.json"),course=pin(config["course"]),features=config["features"])
                curve=[]
                for v in t["records"][79::80]:
                    curve.append(dict(**tag,j=v["j"],loss=round(v["loss"]*1.e6),norm=round(v["norm"]*1.e6),
                        ordinary=v["miss"][0],request=v["miss"][1],withdraw=v["miss"][2],
                        model=v["model"],optimizer=v["optimizer"]))
            assert cfg["file"]==snap and cfg["model"]==fingerprint(net.state_dict())
            fields=dict(items=[dict(**tag,**v)for b in z["results"]for v in b["data"]],
                  earlier=[dict(**tag,**v)for v in z["earlier"]],challenge=[dict(**tag,**v)for v in z["challenge"]],curve=curve)
            for k,vs in fields.items():table[k].extend(vs)
            table["runs"].append(dict(**tag,**meta,start=start,origin=ref["mark"]["file"],model=cfg["model"],
                    file=snap,code=pin(code()),exam=x["stamp"],repeat=sha(d/"repeat.json"),
                    exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),
                    **{k:pin(v)for k,v in fields.items()}))
    table.update(check.stats(**table))
    for k,vs in table.items():
        for j in range(0,len(vs),576):output(f"sparekeyr_{k}_{j//576+1:03d}.csv",vs[j:j+576])
    check.verify()


if __name__=="__main__":
    fit.setup()
    report(Path(sys.argv[1]))
