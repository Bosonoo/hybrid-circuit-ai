"""Export PILOTLIGHT paired evidence locally. No text, candidate names or fitted probes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import pilotlight_read as r
import pilotlight_cases as c
from test_pilotlight_public import summarize
from storyport_pack import safeobj,stamp,sf
from collections import defaultdict


def extract(t,out,i):
    d=out/f"v2pilotlight{i}"
    if not(d/"repeat.json").exists():return
    path=d/"exam.json"
    another=d/"repeat.json"
    first,second=(safeobj(p.read_bytes(),8*2**20)for p in (path,another))
    z=first["proof"]
    assert z==second["proof"] and z["source"]==r.HISTORIES and z["inputs"]==r.SIGNALS and z["scripts"]==r.code()
    assert z["ref"]["seed"]==i and z["ref"]["n"]==1024 and z["ref"]["split"]=="whole"
    prior=out/f"v2briar_eval{i}"/"whole"
    old=safeobj((prior/"exam.json").read_bytes())["proof"]
    assert old==safeobj((prior/"repeat.json").read_bytes())["proof"]and old["ref"]==z["ref"]
    assert z["clock"]==old["clock"]and z["mask"]==old["mask"]
    t["runs"].append(dict(seed=i,writer=z["ref"]["whole"],course=z["source"],signals=z["inputs"],
        exam=sf.digest(path),repeat=sf.digest(another),summary=stamp(z),scripts=stamp(z["scripts"]),
        peak=max(x["peak"]for x in (first,second)),temperature=max(x["temperature"]for x in (first,second)),
        seconds=first["seconds"]+second["seconds"],duration_ok=int(max(x["seconds"]for x in (first,second))<3600),
        ticks=z["calls"],clock=z["clock"],layout=z["layout"]))
    for key in c.KINDS:
        case=z["decisions"][key]
        tag=dict(seed=i,panel=key)
        for row in case["distance"]:t["differences"].append(dict(**tag,**row))
        for age in c.CLOCKS:
            for mode in c.positions(age):
                for bit in ("0","1"):
                    reply=case["trials"][age][mode][bit]
                    ids={k:reply[k]for k in ("origin","after","raw","steps")}
                    for j,record in enumerate(reply["rows"]):
                        assert j==record["j"]
                        t["observations"].append(dict(**tag,age=age,mode=mode,z=int(bit),**ids,
                            probe=case["baseline"][bit]["rows"][j],**record))


def emit(out):
    t=defaultdict(list)
    for i in (1,2,3):extract(t,out,i)
    assert t["runs"]
    t["results"]=summarize(t["observations"],[v["seed"]for v in t["runs"]])
    for name,rows in t.items():
        for at in range(0,len(rows),576):
            report.output(f"pilotlight_{name}_{1+at//576:03d}.csv",rows[at:at+576])
    for q in t["results"]:
        if q["mode"]in ("bare","raise")and q["age"]=="long":
            print("PILOTLIGHT",*[q[k]for k in ("seed","panel","mode","probe_pairs","word_pairs",
                  "ask_pairs","guided_pairs","expression","useful")])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==2
    emit(Path(sys.argv[1]))
