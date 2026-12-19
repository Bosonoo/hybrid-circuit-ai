"""Admit a JSON-only, two-process synthetic replay after local validation.

The input is a dictionary of exactly four measurement documents. No remote
Python, tensors, pickled data, filesystem names or archives are accepted.
All destinations are derived from local arguments and exclusive creation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors
import atlas_scores
import postmark_scores
import report


STAGES=successors.TRIALS
LIMIT=12_000_000


def single(pairs):
    obj=dict(pairs)
    if len(pairs)!=len(obj):
        raise ValueError("duplicate entry")
    return obj


def gate(x):
    if not x:
        raise ValueError("unverified synthetic report")


def read_only(raw,known_metrics=frozenset()):
    gate(0<len(raw)<=LIMIT)
    data=json.loads(raw.decode("utf8"),object_pairs_hook=single)
    def check(q,depth=0):
        gate(depth<25)
        if isinstance(q,list):
            for a in q:
                check(a,depth+1)
        elif isinstance(q,dict):
            for k,v in q.items():
                gate((bool(re.fullmatch(r"[A-Za-z0-9_. -]{1,120}",k)) or k in known_metrics) and ".." not in k)
                check(v,depth+1)
        elif isinstance(q,str):
            gate(len(q)<=4096 and all(c=="\n" or 32<=ord(c)<127 for c in q))
            gate(not re.search(r"[@\\]|(?:https?:|[A-Za-z]:)/|/home/|/users/|[.][.]/|"
                               r"\b(?:\d{1,3}\.){3}\d{1,3}\b|(?:ghp_|hf_|AKIA)\w{15,}",q,re.I))
        elif q is not None:
            gate(type(q) in (int,float,bool) and math.isfinite(q) and abs(q)<1.e18)
    check(data)
    return data


def plan(stage,seed,panel):
    gate(stage in STAGES and seed in (1,2,3) and -1<=panel<13)
    tag=("posts"+stage+str(seed) if panel<0 else "atlas"+stage+str(seed)+f"p{panel:02}")
    start,end="v2"+tag+"cut","v2"+tag+"join"
    origin=15331517 if panel<0 else 21810197+20011*panel
    return start,end,origin


def inspect(package,stage,seed,panel,raw):
    gate(__debug__ and re.fullmatch(r"v2pack[a-z0-9]+",package))
    folder=report.DATA/package
    manifest=(folder/"eval"/"pack.json").read_bytes()
    summary=json.loads((folder/"summary.json").read_bytes())
    gate(summary["header"]==hashlib.sha256(manifest).hexdigest())
    settings=json.loads(manifest)
    gate(stage==settings["model"] and seed in settings["seeds"])
    model=f"v2{stage}{seed}/deploy.pt"
    fingerprint=settings["files"]["data/"+model]
    gate(hashlib.sha256((report.DATA/model).read_bytes()).hexdigest()==fingerprint)
    sources={s.split("/")[-1]:h for s,h in settings["files"].items()
             if s.startswith("src/shared_board/chatgpt/circuit_v2/") and s.endswith(".py")}
    deck=json.loads((folder/"worlds.json").read_bytes())["posts" if panel<0 else str(panel)]
    payload=read_only(raw)
    gate(isinstance(payload,dict) and set(payload)=={"start","end","first","last"})
    a,b,origin=plan(stage,seed,panel)
    for which,prior in (("start",None),("end",a)):
        item=payload[which]
        gate(item["checkpoint"]==model and item["digest"]==fingerprint and item["seed"]==seed)
        gate(item["task"]==("cut" if prior is None else "join") and item["previous"]==prior)
        gate(item["sources"]==sources and item["stage"]=="rehearse_"+stage)
        gate(item["device"]=="cuda" and not item["os_input"] and item["turn"]==160)
        gate(item["origin"]==origin and all(item[k]==v for k,v in deck.items()))
    first=payload["first"]
    gate(first["snapshot"]==f"{a}/live_{origin}.pt" and first["ten"]==f"{a}/ten_{origin}.pt")
    gate(all(re.fullmatch(r"[a-f0-9]{64}",first[k]) for k in ("sha256","ten_sha256")))
    gate(payload["last"]["previous"]==a and payload["last"]["origin"]==origin)
    records={Path(a)/"settings.json":payload["start"],Path(b)/"settings.json":payload["end"],
             Path(a)/f"cut_{origin}.json":first,Path(b)/f"join_{origin}.json":payload["last"]}
    # Reject extra fields against the existing completed fixture on this host.
    for name,item in records.items():
        template=Path("v2postsroundtrip3"+("cut" if name.parent.name==a else "join"))
        reference=template/name.name.replace(str(origin),"15331517")
        keys=set(json.loads((report.DATA/reference).read_bytes()))
        if name.name=="settings.json" and panel>=0:
            keys.update(("study","panel","layouts"))
        gate(set(item)==keys)
    real=report.read
    def checked(key):
        path=Path(key)
        if path in records:
            return records[path]
        gate(("data/"+path.as_posix()) in settings["files"] and path.suffix==".json")
        gate(hashlib.sha256((report.DATA/path).read_bytes()).hexdigest()==settings["files"]["data/"+path.as_posix()])
        return real(path)
    with patch.object(report,"read",checked):
        path=report.DATA/b/f"join_{origin}.json"
        counts,rows,_=(postmark_scores.visits(path) if panel<0 else atlas_scores.collect(path))
        gate(counts["sha256"]==fingerprint and len(rows)==32)
    return records,counts,summary["header"]


def handle(package,stage,seed,panel,raw,admit=False):
    records,counts,header=inspect(package,stage,seed,panel,raw)
    if admit:
        start,end,_=plan(stage,seed,panel)
        for label in (start,end):
            place=report.DATA/label
            gate(place.resolve().parent==report.DATA.resolve() and not place.is_symlink() and not place.exists())
        for label in (start,end):
            (report.DATA/label).mkdir()
        marker=dict(package=header,evidence=hashlib.sha256(raw).hexdigest(),source="isolated evaluation",
                 os_input=False,accounting="separate worker ledger")
        for label in (start,end):
            with (report.DATA/label/"receipt.json").open("x") as f:
                json.dump(marker,f)
        for name,row in records.items():
            with (report.DATA/name).open("x") as f:
                json.dump(row,f,allow_nan=False)
    return {k:v for k,v in counts.items() if type(v) in (int,float,bool)}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--package",required=True)
    cli.add_argument("--model",choices=STAGES,required=True)
    cli.add_argument("--seed",type=int,required=True)
    cli.add_argument("--panel",type=int,default=-1)
    cli.add_argument("--admit",action="store_true")
    args=cli.parse_args()
    raw=sys.stdin.buffer.read(LIMIT+1)
    print(json.dumps(handle(args.package,args.model,args.seed,args.panel,raw,args.admit)))
