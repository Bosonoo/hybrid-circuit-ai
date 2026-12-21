"""Verify every locally packed notebook replay against its original transition tape.

This checker reconstructs synthetic pixels only. It does not import a
trained policy, read any personal screen or contact a remote service.
"""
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
from notepad_reader import (folder,read_set,verified,atlas,Reading,phase,scene,ROUTE,
            targets,behaviour,prior,BLUE,RED,STEPS,VIEWS,MAIN,SIZE,digest,STYLES,VERSIONS)


def payload(root,name):
    assert re.fullmatch("[a-z_0-9]{3,56}",name)
    data=(root/"private_readings"/(name+".html")).read_text("utf-8")
    top,tail=Path(__file__).with_name("notepad_reader.html").read_text("utf-8").split("__DATA__")
    assert data.startswith(top) and data.endswith(tail)
    return json.loads(zlib.decompress(base64.b64decode(data[len(top):-len(tail)],validate=True)))


def run(root,name):
    d=payload(root,name)
    bank,digest0=atlas(root)
    assert d["font"]==digest0
    assert tuple(d["options"])==ROUTE and tuple(d["order"])==STEPS
    assert tuple(d["blue"])==BLUE and tuple(d["red"])==RED
    raw={}
    for j,(key,v) in enumerate(d["images"]):
        picture=zlib.decompress(base64.b64decode(v,validate=True))
        assert sha256(picture).hexdigest()==key and len(picture)==1080000
        raw[j]=v
    tests,_,_=verified()
    shown=set()
    seen=set()
    outputs=[]
    for j,entry in enumerate(d["panels"]):
        assert entry["version"]==VERSIONS[j]
        source=folder(root,d["study"],d["seed"],entry["version"])
        assert entry["receipt"]==digest(source/"restart.json")
        assert len(entry["cases"])==SIZE*2
        for block,stage in enumerate(STYLES):
            total={q:0 for q in (*STEPS,"complete")}
            unique=frames=clips=0
            for p in range(SIZE//2):
                raw0,replies,motions=read_set(source,stage,p)
                pair=tests[stage][2*p:2*p+2]
                check=[prior(r,replies,s,pair[s],pair[s^1]) for s,r in enumerate(raw0["steps"])]
                for s,r in enumerate(raw0["steps"]):
                    j0=block*SIZE+2*p+s
                    case=entry["cases"][j0]
                    assert case["index"]==2*p+s and case["stage"]==stage
                    assert case["stored"]==check[s] and case["paired"]==all(check)
                    assert case["start"]==pair[s]["origin"] and case["edited"]==pair[s]["current"]
                    active=any(pos==j0 for pos,_ in d["examples"])
                    outcomes=case["events"]
                    for step in STEPS:
                        a=outcomes[step]
                        assert a["reached"]==(step in r)
                        assert ("movie" in a)==bool(active and a["reached"])
                        assert a["prompt"]==pair[s][phase(step)]
                        command,wanted=targets(step,pair[s],pair[1-s])
                        assert (a["destination"],a["expected"])==(command,wanted)
                        if step not in r:
                            assert a["passage"]==0
                            continue
                        row=r[step]
                        reply=replies[str(s)+step]
                        allowed={"own":check[s],"other":all(check)}.get(step,True)
                        scored=behaviour(step,row,reply,pair[s],pair[1-s],allowed)
                        total[step]+=scored["right"]
                        assert scored["right"]==a["passage"] and scored["first"]==a["cause"]
                        assert a["echo"]==reply and a["ticks"]==row["ticks"]
                        assert row["moved"]==a["signature"] and row["submitted"]==a["submitted"]
                    total["complete"]+=int(all(outcomes[k]["passage"] for k in MAIN))
                    if not active:
                        continue
                    saved={}
                    other=entry["cases"][j0^1]
                    for step in ("plain","quiet","intro","write","edit","check",*VIEWS,
                                 *(v+"_last" for v in VIEWS)):
                        if step not in r:
                            continue
                        clips+=1
                        move=motions[str(s)+step]
                        prior_step={"write":"intro","edit":"write","check":"edit"}.get(step)
                        if step in VIEWS:
                            prior_step="edit"
                        if step.endswith("_last"):
                            prior_step=step[:-5]
                        xy,text=saved[prior_step] if prior_step else (None,"")
                        if step in VIEWS:
                            text={"own":text,"other":other["content"],"blank":""}[step]
                            assert outcomes[step]["file"]==text
                        part=phase(step)
                        screen=Reading(bank,scene(pair[s],part),pair[s][part],text,cursor=xy)
                        series=outcomes[step]["movie"]
                        assert len(series["frames"])==len(move)+1
                        present=None
                        for index,(base,x,y,down) in enumerate(series["frames"]):
                            if base!=present:
                                pixels=zlib.decompress(base64.b64decode(raw[base]))
                                blank=np.frombuffer(pixels,dtype=np.uint8).reshape(450,800,3)
                                copy=blank.copy()
                                present=base
                                unique+=1
                                shown.add(base)
                            frame=screen.frame()
                            assert down==screen.down and x==round(screen.x) and y==round(screen.y)
                            area=np.s_[y-4:y+5,x-4:x+5]
                            copy[area]=d["red" if down else "blue"]
                            assert np.array_equal(copy,frame)
                            if str(index) in series["receipts"]:
                                assert sha256(copy.tobytes()).hexdigest()==series["receipts"][str(index)]
                            copy[area]=blank[area]
                            if index<len(move):
                                screen.step(move[index])
                            frames+=1
                        assert screen.text==outcomes[step]["echo"]
                        if screen.done and screen.opened==0:
                            text=screen.text
                        saved[step]=((screen.x,screen.y),text)
                    seen.add(j0)
            outputs.append(dict(arm=d["study"],seed=d["seed"],condition=entry["version"],panel=stage,
                        histories=SIZE,films=clips,pictures=unique,frames=frames,**total))
    assert shown==set(raw) and seen=={j for j,_ in d["examples"]}
    return outputs


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    v=cli.parse_args()
    for row in run(v.root,v.name):
        print(*(row[k] for k in ("condition","panel","films","frames","write","own","other","blank","complete")))
