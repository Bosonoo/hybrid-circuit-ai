"""Check the source reader, repeated exam and paired evidence before export."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wordmarkr_totals as totals
from wordmarkr_totals import c
from twoends_scores import read,digest,HERE,ROOT
from wickerr_totals import encode


def study(t,i):
    d=ROOT/f"v2wordmarkr{i}"
    if not(d/"replay.json").is_file():return
    a,b=[read(d/p)for p in ("exam.json","replay.json")]
    x=a["proof"]
    assert x==b["proof"]and x["seed"]==i
    assert x["code"]=={name:digest(HERE/(name+".py"))for name in
            ("wordmarkr_run","wordmarkr_cell","wordmarkr_cases","wordmark_run","wordmark_cell","wordmark_cases")}
    assert set(x["panels"])==set(c.ALL)and set(x["results"])==set(c.ARMS)
    for name,rows in c.decks().items():assert x["panels"][name]==c.stamp(rows)
    parents={}
    for base,which in (("gru","other"),("next","original")):
        home=ROOT/f"v2wordmark{i}"/base
        source=read(home/"replay.json")["proof"]
        assert source==read(home/"exam.json")["proof"]and x[which]==source["model"]
        assert source["fit"]==digest(home/"fit.json")
        assert read(home/"fit.json")["proof"]["weight"]==digest(home/"model.pt")
        parents[base]=source
    for mode in c.ARMS:
        base="gru"if mode=="gru"else"next"
        source=parents[base]
        cfg=source["config"]
        if base=="next":assert (cfg["params"],cfg["state"])==(15945,1397)
        z=dict(seed=i,mode=mode)
        times=a["timings"][mode],b["timings"][mode]
        assert all(0<y["stream_seconds"]<=y["all_seconds"]for y in times)
        t["runs"].append(dict(**z,model=source["model"],params=cfg["params"],state=cfg["state"],
                exam=digest(d/"exam.json"),replay=digest(d/"replay.json"),
                scripts=c.stamp(x["code"]),panels=c.stamp(x["panels"]),source=source["fit"],
                runtime=times[0]["all_seconds"],seconds=times[0]["stream_seconds"],
                checked=times[1]["all_seconds"],again=times[1]["stream_seconds"]))
        assert set(x["results"][mode])==set(c.ALL)
        for p in c.ALL:
            data=x["results"][mode][p]
            assert len(data)==24
            for j in range(24):
                r=data[str(j)]
                if mode in ("gru","first")and p in c.c.ALL:
                    ref=encode(source["records"][p][str(j)]["reads"]["ordinary"])
                    assert r["output"]==ref["choices"]+ref["ties"]
                t["records"].append(dict(**z,panel=p,j=j,output=r["output"],
                    exchange=r.get("exchange",""),change=r.get("change",0.),
                    drift=r["drift"],item=c.stamp(r)))
    totals.assemble(t,i)


def emit():
    t=defaultdict(list)
    for i in range(1,4):study(t,i)
    for k,v in t.items():
        for j in range(0,len(v),900):
            report.output(f"wordmarkr_{k}_{j//900+1:02d}.csv",v[j:j+900])
    print("WORDMARKR",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
