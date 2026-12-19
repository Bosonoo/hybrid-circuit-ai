"""Recount simulated proposals, keeping movement separate from button and wheel."""
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def decoded(fields,values):
    r=dict(zip(fields,values,strict=True))
    assert all(math.isfinite(v) for v in r.values())
    speed=math.hypot(r["vx"],r["vy"])
    assert speed<=6.00001 and abs(r["enable"])<=1.00001
    move=r["enable"]>=.5 and speed>=.08
    contact=max(r["left"],r["right"],r["middle"])
    wheel=r["up"]-r["down"]
    assert move==bool(r["hand"])==bool(r["moved"]) or abs(speed-.08)<1.e-6
    assert (contact>=.65)==bool(r["click"]) or abs(contact-.65)<1.e-6
    assert (abs(wheel)>=.65)==bool(r["wheel"]) or abs(abs(wheel)-.65)<1.e-6
    assert bool(r["pressed"])==bool(r["click"] or r["wheel"]) and r["raw"]==r["keyboard"]
    return dict(speed=speed,**r)


def examine(r,d,prior,stamp):
    comparison=prior["turns"][r["turn"]]
    assert len(r["ids"])==len(set(r["ids"]))==r["matched"]==80 and 214 in r["ids"]
    assert prior["light"][r["turn"]]==r["light"]
    site=[decoded(d["fields"],v) for v in r["site"]]
    assert len(site)==160 and d["index"]==214
    expected=sum(comparison[i]["moved"] for i in r["ids"])
    header=dict(seed=d["seed"],mode=r["mode"],turn=r["turn"],sha256=stamp)
    events=[]
    for event in r["events"]:
        k=event["tick"]
        item=decoded(d["fields"],event["values"])
        assert event["index"] in r["ids"] and 0<=k<160 and (item["hand"] or item["pressed"])
        if event["index"]==214:
            assert item==site[k]
        events.append(dict(**header,i=event["index"],t=k,since_reveal=k-r["frame"][r["ids"].index(event["index"])],**item))
    for i in r["ids"]:
        assert sum(int(x["hand"]+x["pressed"]) for x in events if x["i"]==i)==comparison[i]["moved"]
    return dict(**header,matched=r["matched"],events=expected,motion=sum(int(v["hand"]) for v in events),
        click=sum(int(v["click"]) for v in events),wheel=sum(int(bool(v["wheel"])) for v in events),
        enable=r["enable"],pressure=r["pressure"],site_gate=max(v["enable"] for v in site),
        site_speed=max(v["speed"] for v in site),site_pointer=sum(int(v["hand"]) for v in site)),events


def emit():
    rows=[]
    out=[]
    for seed in (1,2,3):
        p=Path(f"v2sway{seed}")
        if not (report.DATA/p/"sway.json").is_file():
            continue
        d=report.read(p/"sway.json")
        meta=report.read(p/"settings.json")
        stamp=meta["sha256"]
        assert not meta["os_input"] and not meta["updates"] and not meta["usd"]
        assert seed==meta["seed"]==d["seed"] and d["ticks"]==160
        parent=Path(f"v2penpal{seed}greet")
        assert report.read(parent/"penpal.json")["sha256"]==stamp
        assert [(r["mode"],r["turn"]) for r in d["rows"]]==[(m,j) for m in ("clean","late_wrong") for j in range(2)]
        for r in d["rows"]:
            previous=report.read(parent/(r["mode"]+".json"))
            record,events=examine(r,d,previous,stamp)
            rows.append(record)
            out.extend(events)
    if rows:
        report.output("sway.csv",rows)
        if out:
            report.output("sway_events.csv",out)


if __name__=="__main__":
    emit()
