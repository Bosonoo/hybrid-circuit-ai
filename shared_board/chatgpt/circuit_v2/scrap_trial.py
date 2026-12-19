"""Render synthetic requests and walk through individual keyboard edges.

The world changes only on applied events, except for explicit counterfactuals
between trials. Branches never reinsert the words of an expected answer.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import checkpoint
import release
import bookmark_cases
import margin_cases
from bookmark_trial import turn,alter,restored,delta
from margin_sheet import Margin,Pages,install
from book_stream import digest
from scrap_cases import SALT,cases,marker


LIMIT=480
MODES=("self","twin","blank","covered")
KINDS={"silt":"silt","reed":"reed","slate":"slate","quartz":"quartz","rebind":"quartz","bindery":"quartz","dispatch":"pad","dispatchlink":"scrapbook","pagebase":"pad","scrapbook":"scrapbook","mingle":"mingle",
       "facing":"pad","repeatpad":"pad","bookmark":"pad"}


class Screen(Pages):
    def see(self,base,s,mode):
        if mode=="covered":
            # Remove earlier characters from both the page and the echo
            # band. Preserve the real number of emissions and new feedback.
            ink=s.lines.clone()
            n=(s.counts[:,1]-self.snapshot).clamp(0,128)
            ink[:,1]*=torch.arange(128)>=128-n[:,None]
            s=s._replace(lines=ink)
        return super().see(base,s,"clean")


class Writing(Margin):
    unit_limit=96

    def __init__(self,seed,path,kind):
        self.contact_kind=kind
        super().__init__(seed,path)


def weights(run):
    name,width,seed=re.fullmatch("([a-z]+)(base|wide)([123])",run).groups()
    if name not in KINDS:
        raise ValueError("not a page experiment")
    folders=list(release.HOME.glob("v2workspace*/"+run+".f32"))
    if len(folders)!=1:
        raise ValueError("one verified fit required")
    return folders[0].with_suffix(""),int(seed),KINDS[name]


@torch.inference_mode()
def record(run,study):
    path,seed,kind=weights(run)
    net=Writing(seed,path,kind).requires_grad_(False)
    rows=list(cases())
    deck=marker()
    if study in ("bookmark","margin"):
        source=bookmark_cases if study=="bookmark" else margin_cases
        rows=list(source.cases())
        deck=digest(Path(source.__file__)) if study=='bookmark' else source.marker()
    device=Screen("cpu",len(rows))
    views=torch.tensor([r["initial"] for r in rows])
    doc=dict(salt=SALT,source=run,seed=seed,study=study,deck=deck,updates=0,actuated=False,
             code=checkpoint.source(),body=digest(release.HOME/f"v2halo{seed}"/"deploy.pt"),
             weights=digest(path.with_suffix(".f32")),units=net.unit_limit,limit=LIMIT,turns={})
    def send(s,key,branch=None,mode="clean",restart=False):
        started=time.monotonic()
        before=restored(s)
        result,entry=turn(net,device,[r[key] for r in rows],s,mode,restart,LIMIT)
        assert delta(before,s)==0
        entry["seconds"]=time.monotonic()-started
        label=branch or key
        doc["turns"][label]=entry
        print(run,study,label,len(rows),sum(r["end"] for r in entry["rows"]),
              round(entry["seconds"],2),flush=True)
        return result
    start=device.start(net,views)
    if study=="control":
        for task in ("wait","discuss","other"):
            send(start,task)
    else:
        if study=="loaded":
            later=install(device.start(net,torch.full_like(views,2)),[(r["aside"],r["loaded"]) for r in rows])
        else:
            first=send(start,"write")
            later=send(first,"interrupt")
        keys=("copy","colour") if study in ("margin","bookmark") else ("shade","who")
        for mode in MODES:
            fork=alter(later,mode)
            for question in keys:
                send(fork,question,question+"_"+mode,mode,mode=="twin" and question==keys[0])
    return doc


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("study",choices=("own","loaded","control","margin","bookmark"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    directory=checkpoint.private("v2scrap_"+args.run+"_"+args.study)
    if directory.exists():
        raise FileExistsError("result exists")
    out=record(args.run,args.study)
    directory.mkdir(exist_ok=False)
    with (directory/"result.json").open("x",encoding="utf8") as target:
        json.dump(out,target,allow_nan=False)
