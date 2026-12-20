"""Read-only, reproducible DOORWAY replays. Never include private outputs in Git."""
from pathlib import Path
from hashlib import sha256
import argparse
import base64
import json
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

import doorway_run as first
import doorwayr_run as later
from doorway_cases import visits,repeat,subjects,scene,grade,FAMILIES
from doorway_world import Menu
from keyway_world import BASE,UPPER,atlas
from book_train import digest,signature
from longhand import packed


def load(p):
    return json.loads(p.read_bytes())


def proof(a):
    return sha256(a.tobytes()).hexdigest()


def tape(home,label,r,start,model,bank,cursor):
    scene0,prompt=start
    w=Menu(bank,scene0,prompt,cursor=cursor)
    assert proof(w.frame())==r["image"]
    base=r["ticks"]
    movie=r["entered"]
    if movie:
        note=load(home/(label+".json"))
        assert digest(home/(label+".json"))==r["receipt"]
        a=np.load(home/(label+".npy"),allow_pickle=False)
        value=(home/(label+".private")).read_bytes()
        assert proof(a)==note["trace"] and sha256(value).hexdigest()==r["message"]==note["text"]
        assert r["used"]==note["used"] and len(a)==base+r["used"]
    else:
        # Menus with no editor only stored the hash. Reconstruct a first-turn
        # trace by the exact same model. Assert the full tape hash before use.
        assert not cursor and not r["used"]
        trial=Menu(bank,scene0,prompt)
        new,a,data=first.launch(model,None,trial,prompt,False)
        assert new is None and len(a)==base
        assert all(data[x]==r[x] for x in data if x not in ("hidden","restored"))
    assert a.dtype==np.float32 and a.shape==(len(a),3) and len(a)<=first.CAP+first.TICKS+32
    assert proof(a[:base])==r["actions"]
    n=len(a)
    images={}
    film=np.empty((4,n+1),dtype="<u2")
    dropped=[]
    moments={0,base,n,n//2,max(0,n-33)}
    def snapshot(j):
        status=int(w.down)+2*int(w.shift)+4*int(w.focus)+8*int(w.done)+16*int(bool(w.pending))
        film[:,j]=[round(w.x),round(w.y),status,len(w.text)]
        if w.dropped>len(dropped):
            dropped.append(j)
            if len(dropped)==1:
                moments.add(j)
        if j in moments:
            images[j]=proof(w.frame())
    snapshot(0)
    for j,row in enumerate(a,1):
        w.step(row)
        snapshot(j)
        if j==base:
            assert w.selected==r["selected"] and w.opened==r["opened"] and w.attempts==r["presses"]
            if movie:
                assert proof(w.frame())==note["first"]
    assert w.opened==r["opened"] and not w.double and w.dropped==r["dropped"]
    assert len(w.text)==r["characters"] and int(w.down)==r["out_held"] and w.done==r["submitted"]
    if movie:
        assert w.text.encode("ascii")==value
        assert all(note[k]==v for k,v in dict(presses=w.attempts,typed=w.typed,
                              lines=w.row,early=w.early,misses=w.missed,applied=w.applied).items())
    else:
        assert not w.text
    data=dict(stage=r["stage"],prompt=prompt,face=w.case["face"],tiles=w.tiles,labels=w.labels,
         enter=w.enter,layout=w.spots,keys=w.drawn,n=n,frame=packed(film),
         drive=packed(a.T.copy()),landed=w.landed,checks=images,text=w.text,movie=bool(movie),
         lost=dropped,menu=base,levels=[r[k] for k in ("write","reply","rest")],
         **{k:r[k] for k in ("seen","choice","right","entered","opened","clean","correct",
                           "delivered","complete","submitted","bad_press","failure","retries")})
    return data,(w.x,w.y)


def line(root,version,family,seed,bank):
    module=first if version=="doorway" else later
    home=root/("v2"+version+"visit"+family+str(seed))
    net,sens,evidence=module.restore(root,family,seed,"live")
    cfg=module.settings(family,seed,"visit",evidence)
    assert cfg==load(home/"settings.json") and np.array_equal(sens,bank)
    cards=list(subjects())
    asks=list(repeat())
    groups=[dict(name=d["name"],occupation=d["job"],obj=d["obj"],actions=[]) for d in cards]
    for d in visits():
        i,k=d["group"],d["intent"]
        label="part"+str(i)+"_"+str(k)
        doc=load(home/(label+".json"))
        assert doc["setup"]==signature(cfg) and doc["group"]==i and doc["intent"]==k
        assert digest(home/(label+".private"))==doc["control"]
        other=load(home/(label+".private"))
        assert len(doc["rows"])==1+int(k==0 and doc["rows"][0]["clean"])
        cursor=None
        for j,r in enumerate(doc["rows"]):
            stage=r["stage"]
            assert stage==(k if j==0 else 3)
            payload=(d if not j else asks[i])
            request=(scene(i+96+12*j,True),payload["prompt"])
            turn,cursor=tape(home,label+"_"+str(stage),r,request,net,bank,cursor)
            text=turn["text"]
            assert all(r[key]==expected for key,expected in first.rating(payload,"natural",r).items())
            if stage!=2:
                assert r["control"]==sha256(other[j].encode("ascii")).hexdigest()
                assert r["correct"]==grade(cards[i],stage,text,r["submitted"])
                assert not r["delivered"] or (r["clean"] and other[j]==text)
                assert r["complete"]==int(r["success"] and r["delivered"] and r["correct"])
            else:
                assert r["complete"]==r["success"] and not other
            groups[i]["actions"].append(turn)
    for v in groups:
        acts=v["actions"]
        assert [u["stage"] for u in acts] in ([0,3,1,2],[0,1,2])
        v["three"]=all(u["complete"] for u in acts if u["stage"]!=3)
        v["four"]=len(acts)==4 and all(u["complete"] for u in acts)
    return dict(seed=seed,family=family,course=version,identity=evidence["weights"],visits=groups)


@torch.inference_mode()
def build(root,version,families,seeds,name=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bank,_=atlas(root)
    runs=[]
    for family in families:
        for i in seeds:
            trial=line(root,version,family,i,bank)
            visits=trial["visits"]
            moves=[t for v in visits for t in v["actions"]]
            print(version,family,i,sum(v["four"] for v in visits),len(moves),
                  sum(t["n"] for t in moves),sum(t["retries"] for t in moves),flush=True)
            runs.append(trial)
    if name is None:
        return
    assert name.isascii() and name.isalpha() and name.islower()
    view=(root/"private_readings").resolve()
    assert view.is_dir() and view.parent==root and not view.is_relative_to(HERE)
    data=dict(runs=runs,base=BASE,upper=UPPER,
              glyphs=base64.b64encode((255-bank[:2]).astype(np.uint8).tobytes()).decode("ascii"))
    page=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert page.count("__DATA__")==1
    raw=page.replace("__DATA__",json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c")).encode()
    target=view/(name+".html")
    assert not target.is_symlink()
    if target.exists():
        assert target.read_bytes()==raw
    else:
        with target.open("xb") as file:
            file.write(raw)
    print(sha256(raw).hexdigest(),len(raw))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--version",choices=("doorway","doorwayr"),default="doorway")
    cli.add_argument("--families",nargs="+",choices=FAMILIES,default=["balladlarge"])
    cli.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    cli.add_argument("--save")
    a=cli.parse_args()
    build(a.root,a.version,a.families,a.seeds,a.save)
