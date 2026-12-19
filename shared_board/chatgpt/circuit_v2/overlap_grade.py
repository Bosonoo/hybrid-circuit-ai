"""Time-bounded post-test text comparisons, separate from every policy."""
from pathlib import Path
from collections import defaultdict
import json
import argparse
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from overlap_text import GROUPS,HOME,SIZE,TOKEN,opened,matches,symbols
from book_stream import digest
from book_cases import LONG
import checkpoint
import release


def lineage(config):
    if config.get("moor"):
        methods=("salon","fables","moorings")
    elif config.get("lantern"):
        methods=("salon","fables","situations")
    elif config.get("rival"):
        methods=("salon","ballads","rivals")
    elif config.get("bindery"):
        methods=("salon","volumes","errands")
    elif config.get("dispatch"):
        methods=("salon","ballads","dispatch")
    elif config.get("paths"):
        methods=("salon","ballads","paths")
    elif config.get("scrap"):
        methods=("salon","ballads","pages")
    elif config.get("duet"):
        methods=("salon","ballads","voices")
    elif config.get("ballad"):
        methods=("salon","ballads","castclean")
    elif config.get("cast"):
        methods=("dialogues","novellas","castclean")
    elif config.get("weave"):
        methods=("dialogues","novellas","counterfacts")
    elif config.get("chronicle"):
        methods=("discussion","library","changes")
    elif config.get("switch"):
        methods=("discuss","chapters","switch")
    elif config.get("course"):
        methods=("discuss","chapters","practice")
    elif config.get("facing"):
        methods=("discuss","chapters","facing")
    elif config.get("pad"):
        methods=("discuss","chapters","bookmarks" if config.get("bookmark") else "inkpad")
    elif config.get("prose"):
        methods=("chat","fiction")
    else:
        raise ValueError("unsupported corpus")
    expected=[GROUPS[k] for k in methods]
    if config.get("prose"):
        expected.append(0)
    assert list(map(int,config["parts"].split(",")))==expected
    return set(methods)


def files(run):
    assert re.fullmatch(r"[a-z]+(?:base|wide|large)[123]",run)
    paths=list(release.HOME.glob("v2workspace*/"+run+".json"))
    assert len(paths)==1
    return paths[0]


def setup(run):
    p=files(run)
    obj=json.loads(p.read_bytes())
    q=p.with_name(run+"_exam.json")
    exam=json.loads(q.read_bytes())
    assert exam["sha256"]==obj["progress"][-1]["sha256"]
    answer=exam["answers"][-1]
    assert answer["prompt"]==LONG and answer["temp"]==.8
    parents=[]
    included=set()
    while True:
        cfg=obj["plan"]["config"]
        included.update(lineage(cfg))
        parents.append(dict(run=p.stem,source=digest(p),data=cfg["data"]))
        if cfg.get("prose"):
            assert not cfg["origin"]
            break
        parent=("marathon" if p.stem.startswith(("speech","consort","stock","crossbar","parallel","glow","haze","glint")) else "bookmark" if p.stem.startswith(("facing","repeatpad")) else "pad" if cfg.get("bookmark") and not cfg.get("scrap") else "prose")+re.search("(?:base|wide|large)[123]$",run)[0]
        p=files(parent)
        obj=json.loads(p.read_bytes())
        assert obj["progress"][-1]["sha256"]==cfg["origin"]
        assert len(parents)<=3
    all_shards=[f"{k}_{i:03d}" for k in sorted(included) for i in range(GROUPS[k])]
    terms=TOKEN.findall(answer["text"].encode().lower())
    info=dict(run=run,parents=parents,shards=all_shards,words=len(terms),size=SIZE,exam=digest(q),
              output=exam["sha256"],ended=answer["reason"]=="end",audits={},matches={})
    return terms,symbols(terms),info


def run_batch(runs,label):
    assert len(set(runs))==len(runs)
    folder=checkpoint.private(label)
    if folder.exists():
        raise FileExistsError("use a fresh evidence path")
    queries={r:setup(r) for r in runs}
    needed=defaultdict(list)
    for r,(_,_,info) in queries.items():
        for k in info["shards"]:
            needed[k].append(r)
    for j,(k,live) in enumerate(sorted(needed.items())):
        aux=opened(k)
        source=digest(HOME/k/"manifest.json")
        for r in live:
            terms,query,info=queries[r]
            info["audits"][k]=source
            spans=matches(terms,aux,query)
            if spans:
                info["matches"][k]=spans
        del aux
        if j%10==0:
            print(j+1,len(needed),flush=True)
    folder.mkdir(exist_ok=False)
    checkpoint.record(folder/"reuse.json",dict(size=SIZE,items=[q[2] for q in queries.values()]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--label",required=True)
    p.add_argument("runs",nargs="+")
    args=p.parse_args()
    run_batch(args.runs,args.label)
