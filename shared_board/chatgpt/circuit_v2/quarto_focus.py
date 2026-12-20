"""Private, retrospective audit of ONE recorded history, chosen after the fact."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import base64
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import BASE,UPPER,atlas
from longhand import packed
from quarto_match import lp,words,lessons,matches,positions,key
from quarto_run import (subjects,index,folder,Menu,layout,ask,ALL,COURSES,FAMILIES,
                        signature,digest,LOCK,save)
from quarto_replay import load_log,previous


def proof(x):
    return sha256(x.tobytes()).hexdigest()


def reconstruct(bank,home,doc,d):
    locations={None:None}
    scenes=[]
    for r,k in zip(doc["rows"],ALL,strict=True):
        assert k==r["stage"] and r["attempted"]==(previous(k) in locations)
        if not r["attempted"]:
            scenes.append(None)
            continue
        path=home/index(d,k)
        note=load_log(path.with_suffix(".json"))
        assert digest(path.with_suffix(".json"))==r["receipt"]
        wave=np.load(path.with_suffix(".npy"),allow_pickle=False)
        assert proof(wave)==r["trace"]==note["trace"]
        assert wave.dtype==np.float32
        n,base=len(wave),r["ticks"]
        assert wave.shape==(n,3) and n==base+r["used"]
        assert proof(wave[:base])==r["actions"]
        prompt=ask(d,k)["prompt"]
        w=Menu(bank,layout(d,k),prompt,cursor=locations[previous(k)])
        assert proof(w.frame())==r["image"]
        film=np.empty((4,n+1),"<u2")
        lost=[]
        frames={}
        cuts={0,base,n,n//2,max(0,n-33),max(0,base-1)}
        def record(t):
            status=int(w.down)+2*int(w.shift)+4*int(w.focus)+8*int(w.done)+16*int(bool(w.pending))
            film[:,t]=(round(w.x),round(w.y),status,len(w.text))
            if w.dropped>len(lost):
                lost.append(t)
                if len(lost)<=2:
                    cuts.add(t)
            if t in cuts:
                frames[t]=proof(w.frame())
        record(0)
        for t,cmd in enumerate(wave,1):
            w.step(cmd)
            record(t)
            if t==base:
                assert (w.selected,w.opened,w.attempts)==(r["selected"],r["opened"],r["presses"])
                if r["entered"]:
                    assert frames[t]==note["first"]
        assert w.text.encode("ascii")==path.with_suffix(".private").read_bytes()
        assert sha256(w.text.encode()).hexdigest()==r["text"]
        assert w.done==r["submitted"] and w.down==r["pressing"] and w.dropped==r["dropped"]
        assert (w.x,w.y)==(note["x"],note["y"])
        if r["clean"]:
            assert not w.down and not w.double and w.done and w.text==w.send
            locations[k]=(w.x,w.y)
        scenes.append(dict(stage=k,n=n,menu=base,prompt=prompt,face=w.case["face"],tiles=w.tiles,
             labels=w.labels,enter=w.enter,layout=w.spots,keys=w.drawn,frame=packed(film),
             drive=packed(wave.T.copy()),landed=w.landed,checks=frames,text=w.text,lost=lost,
             **{q:r[q] for q in ("opened","retries","choice","submitted","success","failure","right",
                                 "delivered","answer","bad_press","typed_wrong","clean","complete")}))
    return scenes


def report(root,course,family,i,j):
    home=folder(root,family,i,course,"live")
    cfg=load_log(home/"settings.json")
    path=home/("case"+str(j)+".json")
    doc=load_log(path)
    assert cfg["cases"]==LOCK and signature(cfg)==doc["setup"] and doc["i"]==j
    bank,letter=atlas(root)
    d=list(subjects())[j]
    scenes=reconstruct(bank,home,doc,d)
    draft=scenes[0]["text"]
    seq=words(draft)
    assert len(seq)==doc["physical"]["words"]
    key0=key(course,family,i,j,"physical")
    cache=root/("v2quartomatch"+str(i))/(course+".json")
    # This diagnostic searches only the immediate course.
    if cache.exists():
        from imprint import recover
        source=load_log(cache)
        spans=recover(source["rows"][key0],len(seq))
        size=source["total"]
    else:
        spans,_,size=lp.spans({key0:seq},lessons(root,i,course))
        spans=spans[key0]
    m=matches(spans)
    n=sum(r["n"] for r in scenes if r)
    evidence=dict(family=family,seed=i,course=course,i=j,source=digest(path),
          code=digest(Path(__file__)),cases=LOCK,font=letter,words=len(seq),corpus=size,
          frames=sum(len(r["checks"]) for r in scenes if r),steps=n,
          complete=sum(r["complete"] for r in scenes if r),**m)
    print("checked",key0,evidence["words"],size,n,evidence["frames"],m,flush=True)
    trail=root/"v2quartofocus"
    trail.mkdir(exist_ok=True)
    save(trail/(key0+".json"),evidence)
    return dict(info=evidence,scenes=scenes,stages=list(ALL),lead=d["name"],item=d["item"],
          other=d["other"],foil=d["foil"],job=d["job"],through=doc["physical"],
          marks="".join(str(int(x)) for x in lp.coverage(spans)),
          base=BASE,upper=UPPER,glyphs=base64.b64encode((255-bank[:2]).astype(np.uint8).tobytes()).decode())


def build(root,course,family,i,j,title):
    assert title.isascii() and title.replace("_","").isalnum()
    directory=(root/"private_readings").resolve()
    assert directory.is_dir() and directory.parent==root.resolve()
    assert not directory.is_relative_to(Path(__file__).resolve().parent)
    file=directory/(title+".html")
    assert not file.is_symlink()
    data=report(root,course,family,i,j)
    page=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    assert page.count("__DATA__")==1
    raw=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    body=page.replace("__DATA__",raw).encode()
    if file.exists():
        assert file.read_bytes()==body
    else:
        with file.open("xb") as f:
            f.write(body)
    print(title,len(body),sha256(body).hexdigest(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("course",choices=COURSES)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("i",type=int,choices=range(4))
    cli.add_argument("name")
    a=cli.parse_args()
    build(a.root,a.course,a.family,a.seed,a.i,a.name)
