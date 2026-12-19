"""Retain the attempted workspace switches even when a joint panel stops."""
import hashlib
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from import_panel import gate,plan,read_only


def read(path):
    return json.loads(path.read_bytes())


def recount(tab,settings):
    ref=read(report.DATA/"v2postsroundtrip3cut"/"workspace_15331517.json")
    gate(set(tab)==set(ref) and tab["origin"]==settings["origin"])
    gate(tab["wide"] and tab["frames"]==ref["frames"] and tab["hidden"]==0.)
    gate(all(re.fullmatch(r"[0-9a-f]{32,64}",tab[k]) for k in ["image","request"]))
    rows=tab["events"]
    gate(len(rows)==tab["n"]==8)
    gate(tab["opened"]==sum(r["selected"] for r in rows))
    gate(tab["held"]==sum(r["held"] for r in rows))
    gate(tab["opened"]<8 or tab["held"])
    gate(tab["presses"]==sum(r["actual"] for r in rows))
    gate(tab["completed"]==sum(r["complete"] for r in rows))
    gate(tab["unsafe"]==sum(r["unsafe"] for r in rows))
    for j,r in enumerate(rows):
        gate(j==r["id"] and set(r)==set(ref["events"][0]))
        gate(r["request"]==settings["layouts"][j]["request"])
        gate(r["read"]==(r["request"]==r["heard"]))
        gate(r["raw_key_frames"]==r["levels"] and 0<r["ticks"]<=tab["frames"])
        gate(r["selected"]==(r["chosen"]==r["desired"]))
        gate(r["desired"] in range(4) and r["before"] in range(4))
        for key in r["keys"]:
            gate(set(key)==set(ref["events"][0]["keys"][0]))
            gate(0<=key["t"]<r["ticks"] and key["focus"] in range(4))
        unsafe=any(r[k] for k in ("wrong","early","held","stale","other","foreign","blocked","repeat"))
        unsafe|=r["actual"]!=r["lifts"] or r["drift"]
        gate(r["unsafe"]==bool(unsafe))
        reason=("read" if not r["read"] else "binding" if not r["bound"] else "workspace"
                if not r["selected"] else "release" if r["held"] else "violation" if unsafe else None)
        gate(r["first"]==reason and r["complete"]==(reason is None))
    return tab["completed"]


def handle(package,model,seed,index,raw):
    gate(__debug__ and index>=0 and re.fullmatch(r"v2pack[a-z0-9]+",package))
    start,_,origin=plan(model,seed,index)
    folder=report.DATA/package
    header=(folder/"eval"/"pack.json").read_bytes()
    digest=hashlib.sha256(header).hexdigest()
    gate(digest==read(folder/"summary.json")["header"])
    manifest=json.loads(header)
    gate(manifest["model"]==model and seed in manifest["seeds"])
    verified=manifest["files"]
    files={k.split("/")[-1]:v for k,v in verified.items()
           if k.startswith("src/shared_board/chatgpt/circuit_v2/") and k.endswith(".py")}
    data=read_only(raw)
    key="workspace_"+str(origin)
    gate(set(data)=={"settings",key})
    settings=data["settings"]
    pt=f"v2{model}{seed}/deploy.pt"
    gate(verified["data/"+pt]==settings["digest"]==hashlib.sha256((report.DATA/pt).read_bytes()).hexdigest())
    gate(settings["sources"]==files and settings["checkpoint"]==pt)
    gate(settings["origin"]==origin and settings["seed"]==seed and settings["panel"]==index)
    gate(settings["task"]=="cut" and settings["previous"] is None and settings["stage"]=="rehearse_"+model)
    gate(settings["chooser"] and settings["turn"]==160 and settings["device"]=="cuda")
    gate(not (settings["updates"] or settings["os_input"] or settings["usd"]))
    expected=read(folder/"worlds.json")[str(index)]
    gate(all(settings[k]==v for k,v in expected.items()))
    score=recount(data[key],settings)
    dest=report.DATA/start
    gate(not dest.exists() and not dest.is_symlink() and dest.resolve().parent==report.DATA.resolve())
    dest.mkdir()
    data["halted"]=dict(package=digest,source="isolated evaluation",os_input=False,first="workspace",
                        evidence=hashlib.sha256(raw).hexdigest(),completed=score,examiner_stopped=True)
    for k,v in data.items():
        with (dest/(k+".json")).open("x",encoding="utf8") as f:
            json.dump(v,f,allow_nan=False)
    return score
