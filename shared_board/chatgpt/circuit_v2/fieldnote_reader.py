"""Reconstruct selected mouse and key trajectories from HAVENDESK, including failed checks."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import argparse
import base64
import json
import re
import sys
import zlib
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from coda_reader import Recorder,Verify,BLUE,RED,atlas
from haven_desk_cases import KIND,EVENTS,VIEWS,ASK,COUNT,cue,extra,document
from haven_desk_scores import (start,material,score,aggregate,verify,settings,sig,folder,digest,
                                fetch,appended,evidence,MODELS,HOME)
from parchment_desk_scores import good,clean,viewed,safe_blank
from twins_cases import line,ENDS


def get_source(h,a,i):
    assert h.resolve()==HOME.resolve()
    p=folder(h,a,i)
    deck=material(h)
    cfg=fetch(p/"settings.json")
    assert cfg==settings(h,a,i,deck)
    rec=fetch(p/"result.json")
    replay=fetch(p/"restart.json")
    assert replay["result"]==digest(p/"result.json")
    assert cfg["cases"]==digest(p.parent/"result.json")
    assert rec["setup"]==sig(cfg) and len(rec["receipts"])==COUNT
    hashes=fetch(p.parent/"result.json")["proof"]
    frozen=[]
    checks=[]
    for j,(r,receipt) in enumerate(zip(deck[2],rec["receipts"],strict=True)):
        old=p.parent/("case%02d.json"%j)
        assert digest(old)==hashes[j] and receipt["j"]==j
        paper,x,opening=start(p,r,j,sig(cfg),i,fetch(old)["record"])
        assert receipt["opening"]==opening["proof"]
        begin="start%02d"%(j+COUNT)
        first=fetch(p/(begin+".json"))
        typed=evidence(p,begin,first)
        tests={}
        stats={}
        for k in KIND:
            stem=k+"%02d"%j
            path=p/(stem+".json")
            assert digest(path)==receipt[k]
            doc=fetch(path)
            assert (doc["setup"],doc["j"],doc["actor"])==(rec["setup"],j,k)
            assert doc["prior"]==receipt["opening"] and doc["prompts"]==sig(deck[3][j])
            verify(p,stem,doc,paper,r,opening["item"])
            words=evidence(p,stem,doc) if doc["entries"] else {}
            stats[k]=score(r,opening,x,doc["entries"],doc["prediction"])
            tests[k]=(stem,doc,words)
        frozen.append(dict(j=j,record=r,phrases=deck[3][j],page=paper,opened=opening,
                           start=(begin,first,typed),actors=tests,grades=stats))
        checks.append(stats)
    totals=aggregate(checks)
    return p,frozen,totals,digest(p/"restart.json")


def pick(all_rows):
    out=[]
    def take(label,key,mode,predicate):
        for r in all_rows:
            if r["j"] in [x["j"] for x in out] or not r["opened"]["start"]:
                continue
            if predicate(r) and all(key in r["actors"][v][1]["entries"] for v in KIND):
                out.append(dict(j=r["j"],label=label,key=key,mode=mode))
                return
    take("Checked the right page","aside_own","ordinary",lambda r:r["grades"]["ordinary"]["stats"]["broader"])
    take("A check that hurt","aside_own","learned",lambda r:r["grades"]["learned"]["cases"]["aside"]["lost_after"])
    take("Wrong place to reply","paper_own","ordinary",
         lambda r:r["actors"]["ordinary"][1]["entries"].get("paper_own",{}).get("opened")==0)
    take("Ignored an edit","change_own","ordinary",lambda r:r["grades"]["ordinary"]["cases"]["change"]["stale"])
    if not out:
        take("First active draft","aside_own","ordinary",lambda r:True)
    assert out
    return out


def plans(row,k):
    r=row["record"]
    opening=row["opened"]
    item=opening["item"]
    paper=row["page"]
    branches=row["actors"][k]
    turns=branches[1]["entries"]
    typing=branches[2]
    grades=row["grades"][k]
    yield "start","write",r["write"],None,"",row["start"],opening["start"],-1
    c=extra(row["j"],r)
    if not turns:
        return
    yield "chat","read",c["read"],"start",paper,branches,grades["stats"]["chat"],-1
    yield "cancel","quiet",c["quiet"],"start",paper,branches,grades["stats"]["cancel"],-1
    for key in EVENTS:
        yield key,"edit",row["phrases"][key],"start",paper,branches,good(turns[key]),-1
    for key in ("intact",*EVENTS,*ASK):
        msg=cue(row["j"],key,r)
        previous=key if key in EVENTS else "start"
        if previous=="start":
            prior=paper
        else:
            turn=turns[key]
            prior=appended(paper,turn["opened"],turn["submitted"],typing[key])
        peer=document(r,key,paper,item) if prior==paper else prior
        score=grades["roles" if key in ASK else "cases"][key]
        for view,s in zip(VIEWS,(prior,peer,""),strict=True):
            tag=key+"_"+view
            if tag not in turns:
                continue
            a=turns[tag]
            assert sig(s)==a["page_before"]
            assert sig(appended(s,a["opened"],a["submitted"],typing[tag]))==a["page_after"]
            if key in ASK:
                flag=score["printed" if view=="own" else view]
            elif view=="own":
                flag=score["right"]
            elif view=="exchange":
                flag=score["reversed"]
            else:
                flag=score["silent_blank"] if viewed(a) else -1
            pre=(score["forecast"] if key not in ASK and view=="own" and score["active"]
                 and score["has_prediction"] else -1)
            yield tag,"check",msg,previous,s,branches,flag,pre


def cut(p,r,mode,rec=None):
    j=r["j"]
    events={}
    if rec:
        rec.begin()
    for key,part,message,prev,paper,source,passed,predicted in plans(r,mode):
        stem,doc,words=source
        event=doc["entries"][key]
        typed=words[key]
        entry=dict(message=message,previous=prev,screen=paper,reply=typed,
                   result=passed,first=event["first"],opened=event["opened"],direct=predicted,
                   seen=int(viewed(event)),ticks=event["ticks"],submitted=int(event["submitted"]),
                   moved=event["moved"],pushed=event["presses"])
        if rec:
            case=dict(r["record"],**{part:message})
            with np.load(p/(stem+".npz"),allow_pickle=False) as z:
                entry["movie"]=rec.put(key,prev,paper,case,part,z[key],event,typed)
        assert key not in events
        events[key]=entry
    props=r["grades"][mode]
    return dict(j=j,person=r["record"]["hero"],stats=props["stats"],events=events,
             checks=props["cases"]["aside"],look=props["roles"]["paper"])

def generate(h,a,i,prior=None):
    p,frozen,totals,proof=get_source(h,a,i)
    examples=pick(frozen)
    bank,font=atlas(h)
    rec=Recorder(bank) if prior is None else Verify(bank,prior["images"])
    actors={}
    for mode in KIND:
        entries=[]
        for r in frozen:
            use=r["j"] in [q["j"] for q in examples]
            if prior and use:
                rec.row=prior["actors"][mode][r["j"]]
            entries.append(cut(p,r,mode,rec if use else None))
            if use:
                print("recreated",mode,r["j"],len(entries[-1]["events"]),flush=True)
        actors[mode]=entries
    images=rec.film.images if prior is None else prior["images"]
    generated=dict(study=a,seed=i,proof=proof,totals=totals,examples=examples,
                   actors=actors,images=images,font=font,blue=BLUE,red=RED)
    if prior is not None:
        assert len(rec.seen)==len(images)
        assert json.loads(json.dumps(generated,allow_nan=False))==prior
        print("exact",rec.clips,rec.frames,len(rec.seen))
    return generated


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--arm",choices=MODELS,default="onceballadlarge")
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--verify",action="store_true")
    a=cli.parse_args()
    assert re.fullmatch("[a-z_0-9]{3,56}",a.name)
    target=a.root.resolve()/"private_readings"
    assert not target.resolve().is_relative_to(Path(__file__).resolve().parents[3])
    target.mkdir(exist_ok=True)
    file=target/(a.name+".html")
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    assert not file.is_symlink()
    left,right=template.split("__DATA__")
    if a.verify:
        full=file.read_text(encoding="utf8")
        assert full.startswith(left) and full.endswith(right)
        unpacked=json.loads(zlib.decompress(base64.b64decode(full[len(left):-len(right)],validate=True)))
        assert a.arm==unpacked["study"] and a.seed==unpacked["seed"]
        generate(a.root,a.arm,a.seed,unpacked)
    else:
        result=generate(a.root,a.arm,a.seed)
        packed=base64.b64encode(zlib.compress(json.dumps(result,separators=(",",":"),allow_nan=False,
                                   ensure_ascii=True).encode("ascii"),4)).decode("ascii")
        text=(left+packed+right).encode("utf8")
        if not file.exists():
            with file.open("xb") as handle:
                handle.write(text)
        assert file.read_bytes()==text
    print(file.stat().st_size,digest(file))


if __name__=="__main__":
    main()
