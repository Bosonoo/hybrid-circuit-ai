"""An offline reader for verified simulator actions. Does not fit, replan or actuate."""
import argparse
import base64
import json
from pathlib import Path
import struct
import sys
import zlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from caravan_world import Trip
from caravan_cases import examples,sign
from keyway_world import atlas
from frieze_art import TRAVEL,PLACES
from frieze_deck import exams
from frieze_fit import mark
from frieze_world import Strip
from penname_cell import UP,DOWN


def png(a):
    pack=lambda n:struct.pack(">I",n)
    chunk=lambda t,d:pack(len(d))+t+d+pack(zlib.crc32(t+d))
    assert a.shape==(450,800,3) and a.dtype==np.uint8
    body=zlib.compress(b"".join(bytes(1)+row.tobytes() for row in a))
    return bytes.fromhex("89504e470d0a1a0a")+chunk(b"IHDR",pack(800)+pack(450)+bytes([8,2,0,0,0]))+chunk(b"IDAT",body)+chunk(b"IEND",b"")


def b64(b):
    return base64.b64encode(b).decode("ascii")


def trace(world,actions):
    old=world.pen.copy()
    payload=[]
    for a in actions:
        world.step(a)
        gained=[]
        if len(world.pen)!=len(old):
            gained=sorted(world.pen-old)
            old.update(gained)
        assert len(gained)<128
        payload.extend((round(world.x)+32768*int(world.down),round(world.y)+512*len(gained)))
        for x,y in gained:
            payload.extend((x,y))
    assert old==world.pen
    return b64(np.asarray(payload,dtype="<u2").tobytes())


def write(p,b):
    if p.exists():
        if p.read_bytes()!=b:
            raise FileExistsError("choose a new private output")
        return
    with p.open("xb") as out:
        out.write(b)


def record(q,d,w,meta,choice,tag):
    row=json.loads(q.read_bytes())
    a=np.load(q.with_suffix(".npy"),allow_pickle=False)
    assert a.shape[1]==3 and mark(a.tobytes())==row["trace"]
    if choice:
        assert sign(d)==row["cases"] and mark(w.frame().tobytes())==row["frame"]
        request=d["prompt"]
        e=row["choice"]
        answer=TRAVEL[e[1]]+" / "+" · ".join(PLACES[k] for k in e[2:]) if e[0] else "Wait"
        match=e==[1,d["traveller"],*d["order"]]
        heard=bool(row["read"])
        complete=bool(match and row["result"]["all2"] and row["released"] and row["restored"]==10) if d["intent"] else not a.any()
        status=("Ordered trip" if d["intent"] else "Leave blank")
    else:
        request="Assigned "+TRAVEL[d["traveller"]]+" / "+" · ".join(PLACES[k] for k in d["order"])
        answer="Assigned contacts" if tag!="rotate" else "Landmarks shifted by one"
        complete=bool(row["result"]["all2"])
        status="Motor only"
        heard=None
    item=dict(label=request,mode=tag,surface=b64(png(w.image)),initial=[round(w.x),round(w.y)],
            name=answer,pass2=bool(complete),read=heard,requested=status,**meta)
    item.update(path=trace(w,a),ticks=w.n,presses=w.presses,pixels=len(w.pen),sha=row["image"],
                action=row["trace"],within1=bool(row["result"]["all1"]))
    assert mark(w.image.tobytes())==item["sha"] and w.presses==row["result"]["presses"]
    assert w.n==len(a)==row["result"]["ticks"]
    return item


def build(root,name,seeds,families,rules,arms,revision=False):
    assert name.isascii() and name.replace("_","").isalnum()
    target=root/"private_readings"
    target.mkdir(exist_ok=True)
    items=[]
    bank=atlas(root)[0] if families else None
    for i in seeds:
        for family in families:
            for rule in rules:
                which="v2caravanr" if revision else "v2caravan"
                p=root/(which+rule+family+str(i))/"fresh"
                doc=json.loads((p/"complete.json").read_bytes())
                assert len(doc["receipts"])==96
                start=len(items)
                for k,d in enumerate(examples("fresh")):
                    q=p/("trial"+str(k)+".json")
                    assert mark(q.read_bytes())==doc["receipts"][k]
                    w=Trip(bank,d["layout"],d["face"],d["prompt"])
                    meta=dict(seed=i,fit=family,number=k,trip=d["index"],split="CARAVANR" if revision else "CARAVAN")
                    item=record(q,d,w,meta,True,rule)
                    items.append(item)
                print(i,family,rule,len(items)-start,flush=True)
        for mode in arms:
            p=root/("v2frieze"+mode+str(i))
            doc=json.loads((p/"complete.json").read_bytes())
            assert len(doc["receipts"])==48
            for k,d in enumerate(exams()):
                q=p/("trial"+str(k)+".json")
                assert mark(q.read_bytes())==doc["receipts"][k]
                w=Strip(d["layout"])
                meta=dict(seed=i,fit="motor",number=k,trip=k,split="FRIEZE")
                items.append(record(q,d,w,meta,False,mode))
            print(i,mode,48,flush=True)
    assert items
    data=json.dumps(dict(items=items,up=UP,down=DOWN),ensure_ascii=True,separators=(",",":"))
    assert "<" not in data and ">" not in data
    html=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    assert html.count("__PAYLOAD__")==1
    b=html.replace("__PAYLOAD__",data).encode("utf8")
    write(target/(name+".html"),b)
    print(name,len(items),sum(r["ticks"] for r in items),len(b),mark(b))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("name")
    p.add_argument("--seeds",nargs="+",type=int,choices=[1,2,3],default=[1])
    p.add_argument("--families",nargs="*",choices=["balladlarge","briefbase","equalres"],default=["balladlarge"])
    p.add_argument("--rules",nargs="+",choices=["serial","parallel"],default=["serial","parallel"])
    p.add_argument("--arms",nargs="*",choices=["full","drift","rotate"],default=[])
    p.add_argument("--revision",action="store_true")
    a=p.parse_args()
    build(a.root,a.name,a.seeds,a.families,a.rules,a.arms,a.revision)
