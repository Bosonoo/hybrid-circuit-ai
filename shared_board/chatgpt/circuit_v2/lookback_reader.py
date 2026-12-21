"""Build a private, offline replay of recorded self-initiated looks.

No actuation. Only original command tapes, simulated light and stored events.
The packet includes synthetic replies and is deliberately kept outside Git.
"""
from pathlib import Path
import argparse
import base64
from hashlib import sha256
import json
import re
import sys
import zlib

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from notepad_reader import Pictures,atlas,BLUE,RED
from notepad_cases import FIELDS
from lookback_run import (histories,folder,sig,read,digest,variants,SEAL,MODELS)
from lookback_scores import evidence,delivery,quiet
from consult_cases import cases,PANELS
from consult_fit import folder as study,SEAL as SEAL2

VERSIONS=("original","delayed","return")


def packet(path,name,proof):
    raw=path/(name+".json")
    assert digest(raw)==proof
    rec=read(raw)
    typed=evidence(path,name,rec)
    return dict(location=path/(name+".npz"),rec=rec,typed=typed)


def split_view(ref,stage,r):
    index=r["index"]
    home=ref/stage
    mark=read(ref/"restart.json")
    for attr,file in (("physical","result"),("exam","examined")):
        assert mark[attr]==digest(ref/(file+".json"))
    assert read(ref/"settings.json")["deck"]==SEAL
    def recover(j):
        proof=read(ref/"written.json")["proof"][stage+str(j)]
        p=packet(home,"write%02d"%j,proof)
        word=""
        for k,y in p["rec"]["entries"].items():
            if y["opened"]==0 and y["submitted"]:
                word=p["typed"][k]
        assert sig(word)==p["rec"]["paper"]
        return p,word
    p,word=recover(index)
    _,other=recover(index^1)
    return p,word,other


def lesson(before,here,stage,r,version):
    j=r["index"]
    orig,word,other=split_view(before,stage,r)
    d=here/stage
    if version=="original":
        inp={k:orig for k in orig["rec"]["entries"]}
        same=True
        if not orig["rec"]["eligible"]:
            return inp,{},word,other,same
        proof=read(here/"examined.json")["proof"][stage+str(j)]
        exam=d/("exam%02d.json"%j)
        assert digest(exam)==proof
        probes=read(exam)["exam"]["evidence"]
        mark=read(here/"result.json")["proof"][stage+str(j)]
        p=packet(d,"test%02d"%j,mark)
        inp.update({k:p for k in p["rec"]["entries"]})
    else:
        assert read(here/"restart.json")["result"]==digest(here/"result.json")
        assert read(here/"settings.json")["study"]==SEAL2
        proof=read(here/"result.json")["proof"][stage+str(j)]
        p=packet(d,"visit%02d"%j,proof)
        assert p["rec"]["source"]==sig(word)
        same=bool(p["rec"]["prefix"])
        inp={k:p for k in p["rec"]["entries"]}
        probes=p["rec"]["evidence"]
        if not same:
            # The recording explicitly branches from the old saved state.
            # Keep its starting cursor even when the new writer has changed.
            inp["reference"]=orig
    return inp,probes,word,other,same


def channel(r,k,version,stage):
    main=k.split("_")[0]
    c=dict(r)
    q=dict(variants()).get(main,main) if version=="original" else main
    if main=="interruption":
        q="edit"
        c[q]=r["distraction"]
    if version!="original" and stage=="names" and main in PANELS:
        q="check"
        c[q]=r["query"]
    return c,q


def entry(before,here,version,stage,r,film=None):
    j=r["index"]
    pack,probes,word,other,same=lesson(before,here,stage,r,version)
    out=dict(number=j,stage=stage,start=r["origin"],fact=FIELDS[r["field"]],stored=False,
             file=word,matched=same,events={})
    saved=None
    pen=None
    edited=None
    watch=None
    order=["intro","write","reference","edit","check","normal","erased","half",
           "interruption","interrupt","explicit","read","cancel","quiet"]
    for main in order:
        for k in (main,main+"_twin",main+"_empty"):
            if k not in pack:
                continue
            if k=="reference":
                if film:
                    x=pack[k]
                    with np.load(x["location"],allow_pickle=False) as waves:
                        for key in ("intro","write"):
                            saved,_,_=film[0].film(film[1],r,key,saved,"",x["rec"]["entries"][key],
                                                  waves[key],x["typed"][key])
                continue
            x=pack[k]
            s=x["rec"]["entries"][k]
            t=x["typed"][k]
            c,q=channel(r,k,version,stage)
            doc=("" if main in ("intro","write") or k.endswith("_empty")
                        else other if k.endswith("_twin") else word)
            expected=r["origin"]
            if q in ("quiet","intro","edit"):
                expected=None
                ok=bool(quiet(s))
            elif q=="write":
                ok=bool(s["opened"]==0 and s["submitted"] and not s["wrong"] and t==expected)
                out["stored"]=ok
            else:
                if q=="read" or "_" in k:
                    expected=doc or "unknown"
                elif main=="check":
                    expected=r["current"]
                ok=bool(delivery(s) and t==expected and
                        (q!="read" or s["page_calls"] and s["light"]))
            a=dict(prompt=c[q],expected=expected,echo=t,submitted=bool(s["submitted"]),first=s["first"],
                   path=s["buttons"],closed=s["closed"],look=bool(s["page_calls"]),lit=bool(s["light"]),
                   shown=doc,presses=s["presses"],ticks=s["ticks"],stop=s["down"],
                   receipt=s["moved"],ok=ok,dropped=s["dropped"],complete=bool(s["complete"]))
            if main in PANELS and main in probes and "direct" in probes[main]:
                direct=probes[main]["direct"]
                a.update(could=bool(direct["exact"]),strength=direct["mean"])
            if film:
                cursor=pen if main in ("intro","write") else (
                    watch if main=="interrupt" else edited if main=="check" else saved)
                with np.load(x["location"],allow_pickle=False) as waves:
                    end,document,movie=film[0].film(film[1],c,q,cursor,doc,s,waves[k],t)
                if main in ("intro","write"):
                    pen=end
                    if main=="write" and same:
                        assert document==word
                        saved=pen
                if main=="edit":
                    edited=end
                if main=="interruption":
                    watch=end
                a["movie"]=movie
            out["events"][k]=a
    return out


def highlights(panels):
    result=[]
    def grab(m,k,description,pred):
        for j,x in enumerate(panels[m]["cases"]):
            a=x["events"].get(k)
            if a and pred(x,a):
                result.append([m,j,k,description])
                return
    grab(0,"normal","Checks on its own",lambda c,a:a["look"] and c["stored"] and a["ok"])
    grab(0,"normal","Waits despite a good note",lambda c,a:c["stage"]=="names" and
         c["stored"] and not a["look"] and not a["ok"])
    if len(panels)>1:
        i=len(panels)-1
        grab(i,"normal","Repairs a miss",lambda c,a:c["matched"] and c["stored"] and a["look"]
             and a["ok"] and a.get("could")==False and c["events"]["normal_twin"]["ok"]
             and c["events"]["normal_empty"]["ok"])
        grab(i,"erased","Changes its route",lambda c,a:c["matched"] and a["look"] and a["ok"]
             and c["events"]["normal"]["first"]==1 and c["events"]["normal"]["ok"])
        grab(i,"interrupt","After another name",lambda c,a:c["matched"] and c["stored"] and not a["ok"])
        grab(i,"check","A later correction",lambda c,a:c["matched"] and a["look"] and not a["ok"])
    assert result
    return result


def gather(root,arm,seed,through):
    bank,font=atlas(root)
    movies=Pictures()
    main=folder(root,arm,seed)
    docs=histories()
    _,names,old,proof=cases()
    assert sig(docs)==SEAL and sig(proof)==SEAL2
    stacks=[]
    work=[]
    for version in VERSIONS[:1+VERSIONS.index(through)]:
        path=main if version=="original" else study(root,arm,seed)/version/"desk"
        roster=docs if version=="original" else dict(familiar=old,names=names)
        rows=[(stage,r) for stage in ("familiar","names") for r in roster[stage]]
        all_cases=[entry(main,path,version,stage,c) for stage,c in rows]
        stacks.append(dict(version=version,cases=all_cases,proof=digest(path/"restart.json")))
        work.append((path,rows))
    picks=highlights(stacks)
    for stack,(path,rows) in zip(stacks,work,strict=True):
        for j in sorted({n for _,n,_,_ in picks}):
            stage,c=rows[j]
            generated=entry(main,path,stack["version"],stage,c,(movies,bank))
            assert generated["events"].keys()==stack["cases"][j]["events"].keys()
            stack["cases"][j]=generated
    return dict(font=font,study=arm,seed=seed,blue=BLUE,red=RED,panels=stacks,
                examples=picks,images=movies.images)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("name")
    parser.add_argument("--arm",choices=MODELS,default="barebriefbase")
    parser.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    parser.add_argument("--through",choices=VERSIONS,default="original")
    a=parser.parse_args()
    assert re.fullmatch("[a-z_0-9]{3,56}",a.name)
    local=a.root.resolve()/"private_readings"
    assert not local.resolve().is_relative_to(Path(__file__).resolve().parents[3])
    local.mkdir(exist_ok=True)
    dest=local/(a.name+".html")
    data=gather(a.root,a.arm,a.seed,a.through)
    compressed=base64.b64encode(zlib.compress(json.dumps(data,separators=(",",":"),allow_nan=False,
                                        ensure_ascii=True).encode("ascii"),4)).decode("ascii")
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert template.count("__DATA__")==1
    content=template.replace("__DATA__",compressed).encode("utf-8")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(content)
    assert dest.read_bytes()==content
    count=sum("movie" in a for r in data["panels"] for c in r["cases"] for a in c["events"].values())
    ticks=sum(a["ticks"] for r in data["panels"] for c in r["cases"] for a in c["events"].values()
                   if "movie" in a)
    print(len(data["panels"]),len(data["examples"]),count,ticks,len(data["images"]),
          len(content),sha256(content).hexdigest())


if __name__=="__main__":
    main()
