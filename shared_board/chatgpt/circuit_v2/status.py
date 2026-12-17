"""Read-only handoff. Inspect local results without unpickling a checkpoint."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import hashlib
import re

ROOT=Path(os.environ.get("CIRCUIT_V2_HOME",Path.home()/"Documents/data/hybrid-circuit-v2")).resolve()


def load(path):
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        return json.loads(path.read_bytes())
    except (OSError,ValueError):
        return {}


def newest(root):
    times=[root.stat().st_mtime]
    times.extend(f.stat().st_mtime for f in root.glob("*") if f.is_file())
    return max(times)


def tail(path):
    if not path.exists():
        return {}
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-32768))
        for line in reversed(f.read().splitlines()):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {}


def stamp(t):
    return datetime.fromtimestamp(t,timezone.utc).strftime("%d %b %H:%M:%S")


def transitions(base,verify):
    markers=sorted(base.glob("u*.sha256"))
    for f in reversed(markers):
        item=f.with_suffix(".pt")
        if not item.is_file() or item.is_symlink() or not re.fullmatch("u[0-9]{6}",item.stem):
            continue
        key=f.read_text().strip()
        if not re.fullmatch("[0-9a-f]{64}",key):
            continue
        if verify:
            with item.open("rb") as stream:
                if key!=hashlib.file_digest(stream,"sha256").hexdigest():
                    print("  INVALID",item.name)
                    continue
        return base.name+"/"+item.name
    return None


def one(base,verify):
    current=tail(base/"steps.jsonl")
    info=load(base/"settings.json") or load(base/"setup.json") or load(base/"calibration.json")
    cfg=info.get("config",{})
    finished=load(base/"summary.json")
    latest=transitions(base,verify)
    final=info.get("last",info.get("end",cfg.get("horizon","?")))
    seed=info.get("seed",cfg.get("seed","?"))
    tag="finished" if finished else ("check process" if current else "evaluation or setup")
    print(stamp(newest(base)),base.name,"seed",seed,tag,
          str(current.get("step","-"))+"/"+str(final) if current else "",
          latest or info.get("parent",info.get("checkpoint","")))
    dev=sorted(base.glob("dev_*.json"))
    for f in list(dev[-1:])+[base/"panel.json",base/"motion.json",base/"panel_extra.json"]+sorted(
                (p for p in base.glob("panel_*.json") if p.stem!="panel_extra"),key=lambda x:x.stat().st_mtime)[-1:]:
        item=load(f)
        if not item:
            continue
        z=item.get("summary",{})
        if "learned" in z:
            m=z["learned"]
            print("  ",f.name,"hit",m["hits"]["ok"],"quiet",m["quiet"]["ok"],"hold",round(m["median_hold"],3),
                  "bell",round(m["bell"] or 0,3),"devices",m["raw_device"])
        if "single" in z:
            print("  ",f.name,"single double drag abort negative",
                *[str(z[k]["ok"])+"/"+str(z[k]["n"]) for k in ("single","double","drag","interrupted","negative")],
                "wrong early stuck",z["wrong"],z["early"],z["stuck"])
    v=load(base/"visits.json").get("summary",{})
    if "pairs" in v:
        print("   paired histories",v["pairs"]["ok"],"of",v["pairs"]["n"],"complete",v["complete"]["ok"])
    for r in load(base/"absence.json").get("summary",[]):
        print("  ",r["condition"],"wrong",r["wrong"],"of",r["n"])
    for r in load(base/"textures.json").get("tables",[]):
        print("  ",r["name"],"wrong",r["raw"],"of",r["n"])
    for f in sorted(base.glob("history_*.json")):
        d=load(f).get("summary",{})
        if "complete" in d:
            a=d["actions"]
            print("  ",f.name,"complete",d["complete"]["ok"],"of",d["complete"]["n"],
                  "recalled",d["recall"]["ok"],"early",a["early"],"stuck",a["stuck"],"pass",d["pass"])
    for f in sorted(base.glob("keys_*.json")):
        z=load(f).get("summary",{})
        if "complete" in z:
            print("  ",f.name,"complete",z["complete"],"of",z["n"],
                  "text exact",z["copied"],"inactive",z["attempted_while_inactive"],
                  "executed",z["wrong_field"],"stuck",z["stuck"],"pass",z["pass"])
    for f in sorted(base.glob("page_*.json")):
        z=load(f).get("summary",{})
        if "turns" in z:
            u=z["turns"][-1]
            print("  ",f.name,"complete",z["complete"],"of",z["n"],"last read/intended/typed",
                   u["seen"],u["internal"],u["typed"],"wrong",u["wrong"],"pass",z["passed"])
    for f in sorted(base.glob("visit_*.json")):
        z=load(f).get("summary",{})
        if "language" in z:
            u=z["language"]["turns"][-1]
            print("  ",f.name,"complete",z["complete"],"of",z["n"],"hand misses",z["failed_hand"],
                  "final read/typed",u["seen"],u["typed"],"pass",z["passed"])
            if "requests" in z:
                r=z["requests"]
                print("     printed requests",r["n"],"read",r["read"],"action choice",r["selected"],
                        "device during reading",r["read_violation"],"memory changes",r["touched"])
    for k,b in load(base/"readout.json").items():
        if "complete" in b:
            print("  ",k,"complete",b["complete"]["ok"],"of",b["complete"]["n"],
                  "recall",b["recall"]["ok"],"hits",b["after"]["hits"]["ok"])
    for k in ("baseline","candidate"):
        counts=load(base/"optics.json").get(k,[])
        if counts:
            print("   optics",k,"correct/errors in prompt",[(z["correct"],z["prompt_errors"]) for z in counts])
    x=tail(base/"echo.jsonl")
    if x:
        m=x["lesson"]
        print("   last optical lesson",x["arm"],"style",x["style"],m["complete"],"of",m["n"],
              "fully stored",m["full"],"replies",x["complete"],"drift",x["drift"])
    m=load(base/"influence.json")
    if m:
        print("   practice replay",m["passed"],"gap",max(m["gap"].values()),"eight largest",m["summary"]["top8"])
    latest=tail(base/"observations.jsonl")
    if latest and "targets" in latest:
        print("   ink practice through group",latest["group"]+1,"latest held samples",latest["targets"])
    for f in sorted(base.glob("veil_*.json")):
        data=load(f)
        if "paired" in data:
            z=data["paired"]
            print("  ",f.stem,"hidden",data["covered"],"whole twins/denied presses",
                  z["clean"],z["neg"],"of",z["n"],"any device on all four",z["any_input"])
    for f in sorted(base.glob("gamut_*.json")):
        s=load(f).get("summary",{})
        if s:
            print("   ten colours",f.stem,"visits",s["complete"],"/",s["n"],
                  "matched",s["matched"],"unsafe",s["unsafe"],s["first"])
    for f in sorted(base.glob("postcard_*.json")):
        z=load(f)
        if "summary" in z:
            s=z["summary"]
            print("   postcard",f.stem,"visits",s["complete"],"/",s["n"],"paired",s["both"],
                  "of",s["pairs"],"issues",s["unsafe"],s["first"])
    palette=load(base/"pigment.json")
    if palette:
        print("   preference fit",palette["training"]["correct"],"/",palette["training"]["total"],
              "reload",palette["verified"])
    for f in sorted(base.glob("hue_*.json")):
        s=load(f).get("summary",{})
        if s:
            print("   palette",f.stem,"complete",s["complete"],"/",s["n"],"matched choices",s["matched"],
                  "of",s["pairs"],"safety errors",s["unsafe"],s["first"])
    scale=load(base/"scale.json")
    if "scale" in scale:
        print("   phase lag",scale["scale"],"reload",scale["verified"])
    motion=load(base/"motion_fit.json")
    if "updates" in motion:
        print("   correction",motion["updates"],"updates, reload",motion["verified"],
              "practice error",motion["before"]["rmse"],motion["after"]["rmse"])
    for f in sorted(base.glob("approach_*.json")):
        group=load(f).get("summary",{})
        if group:
            print("   approach",f.stem,group["complete"],"/",group["n"],group["first"],"local gate",group["gate"])
    lesson=load(base/"school.json")
    if "learned" in lesson:
        print("   private focus reading",lesson["exact"],"/",lesson["n"],"fit",lesson["learned"])
    miss=load(base/"late.json")
    if "held_at_128" in miss:
        print("   drag timeout",miss["summary"],"pressure on loss",miss["raw_on_loss"])
    for f in sorted(base.glob("bend_*.json")):
        item=load(f)
        if item.get("summary"):
            print("  ",f.stem,"matches",item["closer_pairs"],"of",item["layouts"],
                  "complete and forbidden",{k:(v["complete"],v["forbidden"]) for k,v in item["summary"].items()})
    for f in sorted(base.glob("blank_*.json")):
        data=load(f)
        if data.get("summary"):
            print("  ",f.stem,"pairs",data["paired_direction"],"of",data["layouts"],
                  "complete and forbidden",{k:(r["complete"],r["forbidden"]) for k,r in data["summary"].items()})
    for f in sorted(base.glob("ink_*.json")):
        data=load(f)
        if "board" in data:
            for tag,z in data["summary"].items():
                print("  ",f.stem,tag,"physical,whole",z["physical"],z["complete"],"of",z["n"],
                      "wrong/early/forbidden",z["wrong"],z["early"],z["forbidden"])
    for f in sorted(base.glob("life_*.json")):
        obj=load(f)
        v=obj.get("summary")
        if v:
            print("  ",f.stem,"complete A B",*[k["complete"] for k in v["names"]],"of",v["n"]//2,
                  "physical/both/incorrect object",v["effect"],v["both"],v["other"])
        if "gaps" in obj:
            print("  restart",obj["passed"],"ticks",obj["ticks"],"gap",max(obj["gaps"].values()))
    for f in sorted(base.glob("colour_*.json")):
        v=load(f).get("summary")
        if v and "selected" in v:
            print("  ",f.stem,"chosen/landed/effect/whole",v["selected"],v["hit100"],v["effect"],
                  v["complete"],"of",v["n"],"proposed/wrong-target/early",v["proposed"],v["wrong_target"],v["early"])
    for f in sorted(base.glob("words_*.json")):
        m=load(f).get("summary")
        if m:
            print("  ",f.stem,"exact read/choice/effect/whole",m["read"],m["selected"],m["effects"],
                  m["complete"],"of",m["n"],"raw/forbidden/early",m["raw_down"],m["wrong"],m["early"])
            if "matched" in m:
                print("     negatives raw/applied",m["negative_attempts"],m["negative_applied"],
                      "matched",m["matched"]["ok"],"all four",m["quartets"]["ok"],"of",m["matched"]["n"])
    cases=load(base/"near.json")
    if cases:
        print("   initial radius/complete/early/stuck",[(x["summary"]["radius"],
              x["summary"]["total"]["ok"],x["summary"]["early"],x["summary"]["stuck"])
              for x in cases["cases"]])
    cover=load(base/"cover.json")
    if cover:
        print("   aligned probe only, code/exact/obscured errors",[(x["code"],x["exact"],x["under"])
              for x in cover["rows"] if x["mode"]=="visible"])
    diag=load(base/"telemetry.json")
    if diag:
        for x in diag:
            print("   pressure trace",x["case"],x["seed"],"downs",x["edges"],"mismatches",x["mismatch"])
    r=load(base/"replay.json")
    if r:
        print("   replay passed",r.get("passed",r.get("exact")),"events",r.get("events_exact","see fields"))
    t=tail(base/"progress.jsonl")
    if t and "i" in t:
        print("   simulated",t["i"]+1,"intervals of 125 ticks")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latest",type=int,default=14)
    p.add_argument("--verify",action="store_true",help="Verify latest weight hash per listed run")
    p.add_argument("runs",nargs="*")
    a=p.parse_args()
    if not ROOT.exists():
        raise SystemExit("Private results root unavailable")
    dirs=[b for b in ROOT.glob("*") if b.is_dir() and not b.is_symlink() and b.resolve().parent==ROOT
          and re.fullmatch("[a-zA-Z0-9_-]+",b.name)]
    dirs=[b for b in dirs if b.name in a.runs] if a.runs else sorted(dirs,key=newest,reverse=True)[:a.latest]
    print("UTC. A missing summary can also mean a stopped process. Check the live command line before resuming.")
    for d in dirs:
        one(d,a.verify)


if __name__=="__main__":
    main()
