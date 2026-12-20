"""Reconstruct the two full pen recordings side by side, local static HTML only."""
from pathlib import Path
import json
import sys
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
from frieze_view import record,atlas,mark,Trip,write,UP,DOWN,TRAVEL,PLACES
from switchyard_cases import case,NEW,sign
from switchyard_run import school

OPTIONS=("liveacross","livelocal","inputacross","inputlocal")


def label(goal):
    return " · ".join(PLACES[i] for i in goal)


def verify(row,obs,signature,key,stamp):
    q=obs["outputs"][key]
    assert row["model"]==key and row["state"]==q["state"] and row["choice"]==q["choice"]
    assert row["frame"]==obs["frame"] and row["cases"]==obs["cases"]==signature
    assert row["setting"]==stamp


def make(root,family,seed,name):
    assert name.isascii() and name.replace("_","").isalnum()
    folder=root/("v2switchyard"+family+str(seed))
    stamp=mark((folder/"settings.json").read_bytes())
    cfg=school.load(folder/"settings.json")
    assert cfg["lock"]==school.LOCK and cfg["family"]==family and cfg["seed"]==seed
    target=root/"private_readings"
    target.mkdir(exist_ok=True)
    data=dict(family=family,seed=seed,up=UP,down=DOWN,settings=stamp,keys={})
    bank=atlas(root)[0]
    front=case("front")
    count=periods=misses=0
    for key in OPTIONS:
        pairs=[[] for _ in range(96)]
        for view in NEW:
            readings=school.load(folder/(view+".json"))
            dest=folder/key/view
            done=school.load(dest/"complete.json")
            assert len(done["receipts"])==96 and stamp==readings["setting"]==done["setting"]
            for j,(obs,d) in enumerate(zip(readings["rows"],case(view),strict=True)):
                p=dest/("trial"+str(j)+".json")
                assert mark(p.read_bytes())==done["receipts"][j]
                q=obs["outputs"][key]
                verify(school.load(p),obs,sign(d),key,stamp)
                w=Trip(bank,d["layout"],d["face"],d["prompt"])
                a=record(p,d,w,dict(index=j),True,key)
                bypass=q["bypass"]
                a.update(goal=label(d["order"]) if d["intent"] else "Leave the page blank",
                    bypass=TRAVEL[bypass[1]]+" / "+label(bypass[2:]) if bypass[0] else "Wait",
                    links=q["links"],order=label(front[j]["order"]),travel=TRAVEL[d["traveller"]])
                pairs[j].append(a)
                periods+=a["ticks"]
                count+=1
                misses+=int(not a["pass2"])
            print(key,view,count,flush=True)
        data["keys"][key]=pairs
    raw=json.dumps(data,ensure_ascii=True,separators=(",",":"))
    assert "<" not in raw and ">" not in raw and len(raw)<48000000
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    assert template.count("__PAYLOAD__")==1
    page=template.replace("__PAYLOAD__",raw).encode("utf8")
    write(target/(name+".html"),page)
    print(name,count,periods,misses,len(page),mark(page))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--family",choices=school.FAMILIES,default="balladlarge")
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    make(**vars(cli.parse_args()))
