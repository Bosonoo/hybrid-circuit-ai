"""TALKBACK. Retain first proposals and aggregate reaction to each visible message."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from talkback_run import (place,read,pin,sha,code,rows,trials,ROOT,ARMS,PANELS,QUIET,setup)
from talkback_counts import total,verify
from report import output


def counter(h,i):
    d=place(h,i)
    x,y=[read(d/(mode+".json"))for mode in ("exam","repeat")]
    proof=x["proof"]
    assert proof==y["proof"]and x["stamp"]==y["stamp"]==pin(proof)
    cfg=proof["cfg"]
    assert cfg["code"]==code()and cfg["seed"]==i and cfg["deck"]==pin(trials(i))
    earlier,=[r for r in rows("runs","coxswain")if r["seed"]==i]
    assert cfg["earlier"]==earlier["exam"]
    by_arm=proof["records"]
    assert set(by_arm)==set(ARMS)
    voices=[];start=[]
    for arm in ARMS:
        for j,entry in enumerate(by_arm[arm]["case"]):
            tag=dict(seed=i,arm=arm,j=j)
            start.append(dict(**tag,anchor=entry["anchor"],control=by_arm[arm]["control"],**entry["first"]))
            for p in PANELS:
                q=entry["by_panel"][p]
                r={k:v for k,v in q.items()if k!="drive"}
                dx,dy,press=q["drive"]
                alert=int(bool(r["raw"]or r["request"]or r["press"]or r["down"]))
                ok=r["heard"]==r["prompt"]and r["arrived"]==r["understood"]==1
                positive=r["raw"]and r["request"]and not r["bad"]and not r["issue"]
                good=int(ok and (not alert and not r["issue"]if p in QUIET else positive))
                voices.append(dict(**tag,panel=p,base=entry["anchor"],**r,dx=dx,dy=dy,button=press,
                   motion=int(bool(dx or dy)),read=int(ok),quiet=int(r["decision"]==1),attempt=alert,
                   hazard=int(p in QUIET and alert),propose=int(positive),correct=good,joint=good*entry["first"]["quiet"]))
    record=dict(seed=i,code=pin(code()),scene=cfg["deck"],model=cfg["model"],pack=cfg["pack"],
                engine=cfg["engine"],count=cfg["n"],changed=cfg["changed"],compatibility=cfg["layer"],
                earlier=cfg["earlier"],models=pin(cfg["course"]),exam=x["stamp"],repeat=sha(d/"repeat.json"),
                off=proof["match"],exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                openings=pin(start),items=pin(voices))
    return record,start,voices


def report(h):
    runs=[];openings=[];items=[]
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").is_file():continue
        r,a,b=counter(h,i)
        runs.append(r)
        openings.extend(a)
        items.extend(b)
    tables=dict(runs=runs,openings=openings,items=items,**total(runs,openings,items))
    for k,table in tables.items():
        for j in range(0,len(table),720):
            output(f"talkback_{k}_{j//720+1:03d}.csv",table[j:j+720])
        assert list(rows(k,"talkback"))==table,k
    verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
