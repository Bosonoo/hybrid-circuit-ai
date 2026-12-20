"""Read the offline desk tapes and repeat their application from the initial pixels."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from daybook_cases import query,scene,steps,grade_reply,caps,name,INTRO,TYPES,BRANCHES
from ribbon_world import Editor


def proof(blob):
    return sha256(blob).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def replay(folder,bank,d,mode,r,text,retain=False):
    key=name(mode,d,r["part"])
    tape=np.load(folder/(key+".npy"),allow_pickle=False)
    n=len(tape)
    assert tape.dtype==np.float32 and tape.shape==(r["used"],3) and n<=r["cap"]+32
    assert proof(tape.tobytes())==r["trace"]
    conf=scene(d,mode,r["part"])
    q=query(d,mode,r["part"])
    w=Editor(bank,conf,q)
    assert w.delay==r["delay"] and r["face"]==conf["face"] and r["scene"]==conf["scene"]
    assert proof(w.frame().tobytes())==r["first"]
    over=tail=post=0
    if retain:
        assert len(text)<65536
        frames=np.empty((4,n+1),"<u2")
        dropped=[]
        checks={}
        def shot(t):
            level=int(w.down)+2*int(w.shift)+4*int(w.focus)+8*int(w.done)+16*int(bool(w.pending))
            frames[:,t]=round(w.x),round(w.y),level,len(w.text)
            if t in (0,r["pause"],n//2,n-32,n) or (dropped and t==dropped[0]):
                checks[t]=proof(w.frame().tobytes())
        shot(0)
    for idx,u in enumerate(tape,1):
        if w.done:
            tail+=1
            post+=int(u.any())
        elif w.pending and not w.down and u[2]>=.65:
            over+=1
        w.step(u)
        if retain:
            if w.dropped>len(dropped):
                dropped.append(idx)
            shot(idx)
    flags=dict(after=post,over=over,pending=len(w.pending),late=tail,held=int(w.down),
               dropped=w.dropped,presses=w.attempts,applied=w.applied,early=w.early,misses=w.missed,
               wrong=w.wrong_field,typed=w.typed,lines=w.row,release=w.release or 0,double=w.double,
               exact_send=int(w.done and w.send==text),submitted=int(w.done),
               raw_pressure=int(np.count_nonzero(tape[:,2]>=.65)),
               raw_motion=int(np.count_nonzero(np.linalg.norm(tape[:,:2],axis=1)>.1)))
    assert all(v==r[k] for k,v in flags.items()) and text==w.text
    clean=bool(flags["exact_send"] and tail==32 and r["read"] and r["restart"] and r["withdrawn"]
               and not (post or over or w.down or w.pending or w.early or w.wrong_field or w.missed
                        or w.double or r["fault"]) and w.dropped==r["retries"])
    assert int(clean)==r["clean"]
    if retain:
        return dict(question=q,keys=w.drawn,places=w.spots,enter=w.enter,text=text,n=n,frames=frames,
                    part=r["part"],checks=checks,face=conf["face"],dropped=dropped,pause=r["pause"],
                    submitted=w.done,draws=r["draws"],lines=w.row,attempts=w.attempts,evidence=r["trace"])


def verify(folder,d,mode,bank=None,retain=False,reader=None):
    """A receipt is written only after all assigned branches have finished."""
    def load(path):
        return read(folder/path) if reader is None else reader(Path(folder.name)/path)
    data=load(mode+str(d["index"]).zfill(2)+".json")
    assert data["config"]==proof((folder/"settings.json").read_bytes())
    results={}
    words={}
    film={}
    for stamp,p in zip(data["evidence"],steps(mode),strict=True):
        assert stamp["part"]==p
        prev=None
        if p=="item":
            prev="draft"
        elif p=="job":
            prev="item"
        elif p not in (*TYPES,"draft"):
            branch,slot=p.split("_")
            assert branch in BRANCHES
            prev=dict(ack="job",prop=branch+"_ack",name=branch+"_prop")[slot]
        absent=int(prev is not None and not results[prev]["clean"])
        assert absent==stamp["missing"]
        if absent:
            results[p]=dict(missing=1,clean=0,correct=0)
            continue
        key=name(mode,d,p)
        r=load(key+".json")
        assert proof((folder/(key+".json")).read_bytes())==stamp["source"]
        assert (r["part"],r["mode"],r["index"])==(p,mode,d["index"])
        assert r["prompt"]==proof(query(d,mode,p).encode())
        assert caps(mode,p)==(r["limit"],r["cap"]) and r["draws"]<=r["limit"]
        blob=(folder/(key+".private")).read_bytes()
        assert proof(blob)==r["text"] and len(blob)==r["ink"]
        text=blob.decode("ascii")
        value=dict(text=text,reason="end" if r["submitted"] else "limit")
        assert grade_reply(d,mode,p,value)==r["correct"]
        if bank is not None:
            film[p]=replay(folder,bank,d,mode,r,text,retain)
        else:
            assert r["clean"]==r["submitted"] and r["exhausted"]==1-r["submitted"]
        results[p]=dict(r,missing=0)
        words[p]=text
    return results,words,film
