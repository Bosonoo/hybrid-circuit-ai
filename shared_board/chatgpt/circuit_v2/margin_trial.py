"""New wider windows in a disposable note-taking simulation, with fixed BOOKMARK weights."""
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import checkpoint
import release
from book_stream import digest
from bookmark_trial import turn,alter,restored,delta
from margin_sheet import Frame,Margin,Pages,install
from margin_cases import marker,SALT,cases

MODES=("self","twin","covered")
LIMIT=240


@torch.inference_mode()
def play(seed,variant,visit,family="bookmark"):
    folder=release.HOME/"v2workspacepaper"
    source=family+"wide"+str(seed)
    path=folder/source
    net=(Frame if variant=="strip" else Margin)(seed,path).requires_grad_(False)
    records=dict(salt=SALT,source=source,seed=seed,deck=marker(),variant=variant,visit=visit,updates=0,
                 actuated=False,code=checkpoint.source(),body=digest(release.HOME/f"v2halo{seed}"/"deploy.pt"),
                 weights=digest(path.with_suffix(".f32")),turns={})
    items=list(cases())
    device=Pages("cpu",len(items))
    views=torch.tensor([u["initial"] for u in items])
    def do(s,key,name,mode="clean",restart=False):
        begin=time.monotonic()
        end,entry=turn(net,device,[v[key] for v in items],s,mode,restart,LIMIT)
        entry["seconds"]=time.monotonic()-begin
        records["turns"][name]=entry
        print(source,variant,visit,name,len(items),entry["rows"][0]["ticks"],
              sum(r["end"] for r in entry["rows"]),round(entry["seconds"],3),flush=True)
        return end
    if visit=="full":
        state=device.start(net,views)
        for task in ("write","interrupt"):
            state=do(state,task,task)
    else:
        assert visit=="loaded"
        state=install(device.start(net,torch.full_like(views,2)),[(r["aside"],r["note"]) for r in items])
    check=restored(state)
    for mode in MODES:
        for question in ("copy","colour"):
            do(alter(state,mode),question,question+"_"+mode,mode,mode=="twin" and question=="copy")
            assert delta(state,check)==0
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--family",choices=("bookmark","repeatpad","facing"),default="bookmark")
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    p.add_argument("--visit",choices=("loaded","full"),required=True)
    p.add_argument("--variant",choices=("strip","page"),required=True)
    p.add_argument("--name",required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    target=checkpoint.private(a.name)
    if target.exists():
        raise FileExistsError("use a fresh directory")
    out=play(a.seed,a.variant,a.visit,a.family)
    target.mkdir(exist_ok=False)
    with (target/"result.json").open("x",encoding="utf8") as f:
        json.dump(out,f,allow_nan=False)
