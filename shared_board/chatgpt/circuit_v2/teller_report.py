"""TELLER. Produce synthetic aggregate observations. No generated sentences enter the tree."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teller_counts as counts
import teller_run as trial
from teller_run import hear,verify,room,indices,setup,ask,utterance,sha,pin
from report import output


def collect(h,i,a,side):
    d=room(h,i,a,side)
    z=verify(d/"exam.json")
    assert z==verify(d/"repeat.json")
    cfg=z["cfg"]
    assert cfg["runner"]==sha(Path(trial.__file__))
    assert (cfg["seed"],cfg["arm"],cfg["side"])==(i,a,side)
    who="parent" if side=="original" else a
    _,ref,old=trial.base(h,i,who)
    assert all(ref[k]==v for k,v in cfg["recipient"].items())
    assert pin(old)==cfg["exam"]
    tag=dict(seed=i,arm=a,side=side)
    all_rows=[]
    for n in indices("desk"):
        task=hear.deck(i)[n]
        x,y=(hear.lab.sealed(d/f"{p}_{n}.json") for p in ("exam","repeat"))
        assert x["digest"]==y["digest"]==z["visits"][str(n)]and x["proof"]==y["proof"]
        v=x["proof"]
        assert (v["source"],v["n"],v["task"])==(pin(cfg),n,pin(task))
        for k,((role,line),data,known)in enumerate(zip(task["turns"],v["results"],old[n]["history"],strict=True)):
            assert data["native"]["answer"]==known and set(data)==set(trial.modes(role))
            for mode in trial.modes(role):
                reply=data[mode]["answer"]
                if mode=="same":assert reply==known
                target=task["endpoint"]if role=="route"else task["location"]if role=="place"else ""
                gap=old[n]["checks"][0]["gap"]if role=="route"else []
                obs=utterance(reply)
                assert obs["request"]==pin(line)
                hit,loose=ask(target,reply)
                all_rows.append(dict(**tag,n=n,k=k,role=role,mode=mode,**obs,**data[mode]["detail"],
                     exact=hit,short=loose,goal=pin(target),gaps=pin(gap),margin=round(min(gap)*1.e6)if gap else 0,
                     solo=pin(reply["base"][0]),initial=pin(reply["ids"][0]),proposal=pin(reply["raw"][0]),
                     sequence=pin(reply["ids"]),attempt=pin(reply["raw"]),dest=pin(reply["routes"]),
                     exam=x["digest"],repeat=y["digest"],ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])))
    job=dict(**tag,source=pin(cfg),author=cfg["recipient"]["model"],other=cfg["donor"]["model"],model=cfg["runner"],
            current=cfg["original"][0],later=cfg["original"][1],replace=cfg["exchange"][0],updated=cfg["exchange"][1],
            relay=cfg["count"][0],advance=cfg["count"][1],exam=pin(z),repeat=pin(z),items=pin(all_rows))
    return job,all_rows


def report(h,plans):
    raw={"jobs":[],"items":[]}
    for key in plans:
        seed,a=key.split("/")
        for side in trial.SIDE:
            job,items=collect(h,int(seed),a,side)
            raw["jobs"].append(job)
            raw["items"].extend(items)
    assert raw["jobs"]and all(j in raw["jobs"]for j in counts.rows("jobs","teller"))
    raw.update(counts.aggregate(**raw))
    for k,v in raw.items():
        for j in range(0,len(v),480):output(f"teller_{k}_{j//480+1:03d}.csv",v[j:j+480])
        assert list(counts.rows(k,"teller"))==v
    counts.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]),sys.argv[2:])
