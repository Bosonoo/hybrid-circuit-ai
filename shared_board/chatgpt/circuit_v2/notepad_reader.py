"""Local synthetic notebook inspection. No weights, operating system or external site.

A branch is a continuation of the post-edit state. Replaying each branch
requires its true starting cursor, the document actually written on the
paired branch, the recorded displacements and pressure and the original
renderer. Do not reconstruct an answer from its target or its printed score.
"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import atlas,BLUE,RED
from notepad_run import files,verified,read,digest,recovered_files,scene,Reading,replay_scene,sig
from notepad_scores import (MAIN,STEPS,STYLES,SIZE,MODELS,VIEWS,behaviour,targets,prior,check_edge)
from notepad_cases import FIELDS,ROUTE

VERSIONS=("original","lesson","vision")


def folder(root,arm,seed,version):
    name=arm+str(seed)
    src={"original":root/("v2notepad"+name)/"own",
         "lesson":root/("v2absence"+name)/"label",
         "vision":root/("v2afterimage"+name)}
    return src[version]/"desk"


def read_set(path,stage,no):
    last=read(path/"restart.json")
    assert last["exam"]==digest(path/"result.json")
    result=read(path/"result.json")
    src,raw,wave=files(path/stage,no)
    assert digest(src)==result["panels"][stage+str(no)]
    payload=read(src)
    assert payload["stage"]==stage and payload["pair"]==no
    assert payload["settings"]==result["configuration"]==sig(read(path/"settings.json"))
    assert digest(wave)==payload["actions"] and digest(raw)==payload["text"]
    with np.load(wave,allow_pickle=False) as o:
        actions={k:o[k] for k in o.files}
    text=read(raw)
    assert set(text)==set(actions)=={str(q)+k for q,series in enumerate(payload["steps"]) for k in series}
    for side,row in enumerate(payload["steps"]):
        check_edge(row,side,text,actions)
        key=stage+str(2*no+side)
        if payload["states"][side]:
            assert last["verified"][key]["restored"]==payload["states"][side]
            assert last["verified"][key]["trace"]==row["check"]["moved"]
        else:
            assert key not in last["verified"] and "check" not in row
    return payload,text,actions


def phase(k):
    return "read" if k in VIEWS else "last" if k.endswith("_last") else k


def rate(path,panel,stage,n):
    ok=[]
    raw,typed,_=read_set(path,stage,n)
    for side,c in enumerate(panel):
        ok.append(prior(raw["steps"][side],typed,side,c,panel[1-side]))
    notes=[recovered_files(raw["steps"][s],s,typed) for s in range(2)]
    for side,c in enumerate(panel):
        spec=panel[1-side]
        steps={}
        for k in STEPS:
            tag,word=targets(k,c,spec)
            record=dict(prompt=c[phase(k)],destination=tag,expected=word,reached=False,passage=0)
            scene0=raw["steps"][side].get(k)
            if scene0 is not None:
                emitted=typed[str(side)+k]
                available={"own":ok[side],"other":all(ok)}.get(k,True)
                x=behaviour(k,scene0,emitted,c,spec,available)
                record.update(reached=True,passage=x["right"],menu=x["start"],cause=x["first"],
                    opened=x["opened"],buttons=scene0["buttons"],viewed=scene0["view"],
                    echo=emitted,submitted=scene0["submitted"],dropped=scene0["dropped"],
                    attempts=scene0["presses"],ticks=scene0["ticks"],closed=scene0["closed"],
                    before=scene0["before"],signature=scene0["moved"],qualifies=int(available))
                if k in VIEWS:
                    record["file"]={"own":notes[side],"other":notes[1-side],"blank":""}[k]
            steps[k]=record
        assert len({steps[k]["before"] for k in ("check",*VIEWS) if steps[k]["reached"]})<=1
        first=next((k for k in MAIN if not steps[k]["passage"]),"clear")
        yield dict(stage=stage,index=2*n+side,fact=FIELDS[c["field"]],start=c["origin"],
             edited=c["current"],content=notes[side],stored=int(ok[side]),paired=int(all(ok)),
             first=first,complete=int(first=="clear"),events=steps)


class Pictures:
    def __init__(self):
        self.images=[]
        self.lookup={}

    def number(self,base):
        assert base.shape==(450,800,3) and base.dtype==np.uint8
        raw=base.tobytes()
        key=sha256(raw).hexdigest()
        if key not in self.lookup:
            packet=base64.b64encode(zlib.compress(raw,2)).decode("ascii")
            assert zlib.decompress(base64.b64decode(packet))==raw
            self.lookup[key]=len(self.images)
            self.images.append([key,packet])
        return self.lookup[key]

    def film(self,bank,c,k,cursor,document,series,wave,written):
        query=phase(k)
        end,paper=replay_scene(bank,c,query,cursor,document,wave,series,written)
        screen=Reading(bank,scene(c,query),c[query],document,cursor=cursor)
        frames=[]
        stamps={}
        triggers={0,len(wave),series["menu"],series["appeared"]}
        picture=None
        for j in range(len(wave)+1):
            change=(j==0 or screen.changed)
            if change or j in triggers:
                raw=screen.frame()
                if change:
                    picture=self.number(screen.base)
                stamps[j]=sha256(raw.tobytes()).hexdigest()
            x,y=round(screen.x),round(screen.y)
            assert 4<=x<796 and 4<=y<446 and picture is not None
            if change or j in triggers:
                exact=screen.base.copy()
                exact[y-4:y+5,x-4:x+5]=RED if screen.down else BLUE
                assert np.array_equal(raw,exact)
            frames.append((picture,x,y,int(screen.down)))
            if j<len(wave):
                screen.step(wave[j])
        assert (screen.x,screen.y)==end and screen.text==written
        assert stamps[0]==series["visible"] and stamps[len(wave)]==series["end"]
        if series["appeared"]>0:
            assert stamps[series["appeared"]]==series["page"]
        return end,paper,dict(frames=frames,receipts=stamps,menu=series["menu"],page=series["appeared"])


def render(storage,path,bank,c,entry):
    side=c["index"]%2
    packet,text,actions=read_set(path,entry["stage"],entry["index"]//2)
    row=packet["steps"][side]
    records=entry["events"]
    def visit(k,pen=None,doc=""):
        if k not in row:
            return None,doc
        key=str(side)+k
        cursor,paper,clip=storage.film(bank,c,k,pen,doc,row[k],actions[key],text[key])
        records[k]["movie"]=clip
        return cursor,paper
    for k in ("plain","quiet"):
        visit(k)
    pen,paper=None,""
    for k in ("intro","write","edit"):
        pen,paper=visit(k,pen,paper)
    assert paper==entry["content"]
    visit("check",pen,paper)
    for branch in VIEWS:
        end,payload=visit(branch,pen,records[branch].get("file",""))
        visit(branch+"_last",end,payload)


def examples(panels):
    first=panels[0]["cases"]
    last=panels[-1]["cases"]
    examples=[]
    def pick(goal,label):
        j=next((i for i,(a,b) in enumerate(zip(first,last)) if goal(a,b)),None)
        if j is not None and j not in [u[0] for u in examples]:
            examples.append([j,label])
    pick(lambda a,b:b["complete"],"First complete")
    pick(lambda a,b:a["events"]["write"].get("closed")==4 and a["events"]["write"].get("menu")==0,
         "First hidden marker")
    pick(lambda a,b:b["events"]["blank"]["passage"] and not a["events"]["blank"]["passage"],
         "First improved blank")
    pick(lambda a,b:b["stage"]=="reworded" and not b["complete"] and b["events"]["blank"]["reached"],
         "First later wording miss")
    pick(lambda a,b:b["paired"] and b["events"]["other"]["passage"],"First exchanged file")
    if not examples:
        examples=[[0,"First attempt"]]
    return examples


def gather(root,arm,seed,through):
    tests,_,_=verified()
    bank,font=atlas(root)
    packs=[]
    movies=Pictures()
    for v in VERSIONS[:VERSIONS.index(through)+1]:
        path=folder(root,arm,seed,v)
        cases=[]
        for stage in STYLES:
            for n in range(SIZE//2):
                cases.extend(rate(path,tests[stage][n*2:n*2+2],stage,n))
        assert len(cases)==2*SIZE
        packs.append(dict(version=v,cases=cases,receipt=digest(path/"restart.json")))
    examples0=examples(packs)
    for panel in packs:
        path=folder(root,arm,seed,panel["version"])
        for j,_ in examples0:
            sample=panel["cases"][j]
            c=tests[sample["stage"]][sample["index"]]
            render(movies,path,bank,c,sample)
    return dict(font=font,study=arm,seed=seed,blue=BLUE,red=RED,options=ROUTE,panels=packs,
                examples=examples0,images=movies.images,order=STEPS)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("name")
    parser.add_argument("--arm",choices=MODELS,default="barebriefbase")
    parser.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    parser.add_argument("--through",choices=VERSIONS,default="vision")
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
