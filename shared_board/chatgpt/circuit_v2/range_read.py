"""RANGE A. A privileged probe, never part of selecting a word, look or click."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ownvoice_read import OPEN,GUIDES,TOTAL,RESERVE,RIDGE,TOL,decode,count


VIEWS=("centred","tanh8","rms")


def projected(matrix,version):
    x=np.asarray(matrix,dtype=np.float32)
    assert x.shape[-1]==8 and np.isfinite(x).all()
    if version=="centred":
        return x
    if version=="tanh8":
        return np.tanh(x/8.)
    if version=="rms":
        return x/np.sqrt(1.+np.mean(x*x,-1,keepdims=True))
    raise ValueError(version)


def nonlinearity(x):
    y=projected(x,"tanh8")
    return dict(values=int(x.size),crossed=int(np.sum(abs(x)>24)),near=int(np.sum(abs(y)>.995)),
             flat=int(np.sum(abs(y)==1.)),absolute=float(np.median(abs(x))),
             peak=float(abs(x).max()))


def panels(data,stories):
    x=np.asarray(data,dtype=np.float32)
    assert x.shape==(TOTAL,6,8) and len(stories)==TOTAL
    details=[]
    results=[]
    for kind in VIEWS:
        features=projected(x,kind)
        teach=features[:OPEN,:GUIDES].reshape(-1,8)
        query=features[OPEN:].reshape(-1,8)
        pred,marks=decode(teach,np.tile(np.arange(4),OPEN),query)
        records=[]
        for j,key in enumerate(pred):
            question,b=divmod(j,6)
            q=question+OPEN
            h=stories[q]["alternatives"][b]
            is_given=int(b<GUIDES)
            if is_given:
                assert h["item"]==b
            included=int(h["item"]>=0 and (is_given or stories[q]["role"]==0))
            records.append(dict(j=q,trial=b,probe=is_given,allowed=included,item=h["item"],
                 match=included*int(key==h["item"]),prediction=int(key),lead=float(marks[j]),
                 view=kind,direct=included*h["continued"],verified=h["same"]))
        details.extend(records)
        results.append(dict(view=kind,**count(records)))
    assert all(row["eligible"]==results[0]["eligible"] for row in results)
    orig,current,adjusted=[r["scripted"] for r in results]
    decision=dict(**nonlinearity(x),dropped=orig-current,recovered=adjusted-current,
          loss=int(orig-current>=4),effect=int(orig-current>=4 and adjusted-current>=3))
    return results,details,decision


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def from_run(p,fetch=read):
    m=fetch(p/"result.json")
    assert len(m["records"])==TOTAL
    logs=[]
    data=[]
    for j,tag in enumerate(m["records"]):
        src=p/("trial%02d.json"%j)
        assert digest(src)==tag
        r=fetch(src)
        assert r["j"]==j and r["setup"]==m["settings"]
        q=src.with_suffix(".private")
        assert digest(q)==r["signals"]
        data.append(read(q)["post"])
        logs.append(r)
    return panels(data,logs)


if __name__=="__main__":
    for p in sorted(Path(sys.argv[1]).glob("v2ownvoice*")):
        if not (p/"result.json").is_file():
            continue
        u,_,z=from_run(p)
        print(p.name,z)
        for row in u:
            print(row["view"],row["scripted"],row["free"],row["eligible"],row["recovered"],row["ties"])
