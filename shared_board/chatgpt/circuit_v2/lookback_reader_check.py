"""Re-render every shown tick from command tapes on the offline synthetic desk."""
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
from lookback_reader import (atlas,lesson,histories,cases,channel,highlights,BLUE,RED,folder,study,
                             digest,entry,VERSIONS)
from notepad_desk import scene,Reading

def payload(root,name):
    assert re.fullmatch("[a-z_0-9]{3,56}",name)
    data=(root/"private_readings"/(name+".html")).read_text("utf-8")
    top,tail=Path(__file__).with_name("lookback_reader.html").read_text("utf-8").split("__DATA__")
    assert data.startswith(top) and data.endswith(tail)
    return json.loads(zlib.decompress(base64.b64decode(data[len(top):-len(tail)],validate=True)))


def run(root,name):
    d=payload(root,name)
    bank,digest0=atlas(root)
    assert d["font"]==digest0
    assert tuple(d["blue"])==BLUE and tuple(d["red"])==RED
    assert highlights(d["panels"])==d["examples"]
    shown=set()
    first=folder(root,d["study"],d["seed"])
    two=study(root,d["study"],d["seed"])
    _,names,old,_=cases()
    reports=[]
    for idx,p in enumerate(d["panels"]):
        version=VERSIONS[idx]
        here=first if not idx else two/version/"desk"
        assert version==p["version"] and digest(here/"restart.json")==p["proof"]
        tests=histories() if not idx else dict(names=names,familiar=old)
        views=clips=matches=0
        for pos,row in enumerate(p["cases"]):
            stage="familiar" if pos<24 else "names"
            r=tests[stage][pos%24]
            canonical=entry(first,here,version,stage,r)
            active=pos in {j for _,j,_,_ in d["examples"]}
            assert {k:v for k,v in row.items() if k!="events"}=={
                       k:v for k,v in canonical.items() if k!="events"}
            assert row["events"].keys()==canonical["events"].keys()
            for k,v in row["events"].items():
                assert canonical["events"][k]=={nm:y for nm,y in v.items() if nm!="movie"}
                assert ("movie" in v)==active
            if not active:
                continue
            packets,_,saved,other,same=lesson(first,here,stage,r,version)
            ends={}
            for k,v in row["events"].items():
                base_key=k.split("_")[0]
                with np.load(packets[k]["location"],allow_pickle=False) as data:
                    wave=data[k]
                stem={"intro":None,"write":"intro","interrupt":"interruption","check":"edit"}.get(
                                base_key,"write")
                cursor=ends[stem] if stem else None
                if stem=="write" and not same:
                    old_packet=packets["reference"]
                    cursor=None
                    for loc in ("intro","write"):
                        scene0=Reading(bank,scene(r,loc),r[loc],"",cursor=cursor)
                        with np.load(old_packet["location"],allow_pickle=False) as tapes:
                            for cmd in tapes[loc]:
                                scene0.step(cmd)
                        cursor=scene0.x,scene0.y
                text=saved if stem not in (None,"intro") else ""
                if k.endswith("_twin"):
                    text=other
                if k.endswith("_empty"):
                    text=""
                assert text==v["shown"]
                c,q=channel(r,k,version,stage)
                screen=Reading(bank,scene(c,q),c[q],text,cursor=cursor)
                film=v["movie"]
                assert len(film["frames"])==len(wave)+1
                current=None
                for a,(base,x,y,down) in enumerate(film["frames"]):
                    if current!=base:
                        proof,tape=d["images"][base]
                        raw=zlib.decompress(base64.b64decode(tape,validate=True))
                        assert proof==sha256(raw).hexdigest()
                        surface=np.frombuffer(raw,dtype=np.uint8).reshape(450,800,3)
                        copy=surface.copy()
                        current=base
                        shown.add(base)
                    assert (x,y,down)==(round(screen.x),round(screen.y),int(screen.down))
                    area=np.s_[y-4:y+5,x-4:x+5]
                    copy[area]=RED if down else BLUE
                    assert np.array_equal(copy,screen.frame())
                    if str(a) in film["receipts"]:
                        assert sha256(copy.tobytes()).hexdigest()==film["receipts"][str(a)]
                        matches+=1
                    copy[area]=surface[area]
                    if a<len(wave):
                        screen.step(wave[a])
                    views+=1
                assert screen.text==v["echo"]
                clips+=1
                ends[k]=screen.x,screen.y
        reports.append(dict(version=version,questions=len(p["cases"]),movies=clips,
                            frames=views,hashes=matches))
    assert len(shown)<=len(d["images"])
    return reports


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    r=cli.parse_args()
    for report in run(r.root,r.name):
        print(report)
