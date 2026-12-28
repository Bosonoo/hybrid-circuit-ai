"""OVERRULER. Verify model hashes, repeatability and answer invariants before reporting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from overruler_run import (before,trained,version,load,place,sha,read,pin,DECK,ALL,fingerprint)
from overruler_counts import FIELDS,total,verify
from report import output


def report(h):
    tabs={k:[]for k in FIELDS}
    for i in (1,2,3):
        d=place(h,i)
        x,y=[read(d/(f+".json"))for f in ("exam","repeat")]
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        assert cfg["deck"]==DECK and cfg["seed"]==i and cfg["code"]==version()
        for a in ALL:
            tag=dict(seed=i,arm=a)
            if a=="register":
                note=dict(params=0,words=0,replay=0,start="frozen",model=cfg["reader"],course="na",
                            material="na",order="na",pre="na",end="na",fit_ms=0)
            else:
                model,end=(trained(a).load if trained(a)else load)(h,i,a)
                start=read((trained(a).place if trained(a)else place)(h,i,a)/"pre.json")
                assert cfg["models"][a]==fingerprint(model.state_dict())==end["rows"][-1]["model"]
                head=end["cfg"]
                assert head["parent"]==cfg["reader"]
                note=dict(words=head["observed"]*8,params=head["params"],replay=end["replay"],start=head["start"],model=cfg["models"][a],
                   course=head["course"],material=head["material"],order=head["order"],pre=start["mark"]["file"],
                   end=end["mark"]["file"],fit_ms=round(end["seconds"]*1000))
                for r in end["rows"]:
                    tabs["steps"].append(dict(**tag,**{k:r[k]for k in ("j","index","cost","norm","attention",
                      "total","active","sites","yes","lesson","prior","quiet")},model=r.get("model",""),
                      optimizer=r.get("optimizer","")))
            basis="na"if a in ("register","bound","twin")else head["original"]
            tabs["runs"].append(dict(**tag,**note,base=basis,code=pin(cfg["code"]),deck=DECK,reader=cfg["reader"],
                parent=cfg["parent"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
            for obj in z["blocks"]:
                pack=dict(**tag,deck=obj["deck"],depth=obj["depth"])
                tabs["items"].extend(dict(**pack,**v)for v in obj["data"][a]["records"])
                tabs["negative"].extend(dict(**pack,**v)for v in obj["data"][a]["negative"])
                tabs["safety"].extend(dict(**pack,**v)for v in obj["data"][a]["safety"])
    tabs.update(total(**tabs))
    for k,data in tabs.items():
        for n in range(0,len(data),384):output(f"overruler_{k}_{n//384+1:03d}.csv",data[n:n+384])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
