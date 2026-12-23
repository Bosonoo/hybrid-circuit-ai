"""SAMEWINDOW simulator snapshots. A fixed, non-executable tensor format."""
from pathlib import Path
import sys
import json
from hashlib import sha256
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from samewindow_cell import State,Frame
from samewindow_world import Room
from afterimage_cell import Surface
from keyway_cell import Pen
from ribbon_cell import LiveSheet
from book_train import atomic

ALLOWED={k.__name__:k for k in (State,Frame,Surface,LiveSheet,Pen)}


def pack(obj):
    data={}
    def add(value):
        if isinstance(value,(torch.Tensor,np.ndarray,np.generic)):
            if torch.is_tensor(value):
                a=value.detach().cpu().numpy()
                k="t"
            else:
                a=np.asarray(value)
                k="s" if isinstance(value,np.generic)else "a"
            assert a.dtype.kind in "biuf" and np.isfinite(a).all()
            name="v"+str(len(data))
            data[name]=a.copy()
            return [k,name]
        if isinstance(value,(tuple,list)):
            key=type(value).__name__
            assert key in ALLOWED or key in ("list","tuple")
            return [key,[add(x)for x in value]]
        if isinstance(value,dict):
            assert all(type(k)==str for k in value)
            return ["d",[[k,add(value[k])]for k in sorted(value)]]
        assert type(value) in (bool,float,int,str,type(None)),type(value)
        return ["p",value]
    body=add(obj)
    data["structure"]=np.frombuffer(json.dumps(body,allow_nan=False,separators=(",",":")).encode(),np.uint8)
    return data


def stamp(data):
    h=sha256()
    for name in sorted(data):
        x=data[name]
        h.update(str((name,x.dtype.str,x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def identity(state,world):
    assert state.ticks==world.time
    return stamp(pack((state,world.recall())))


def unpack(data):
    def get(pair):
        k,x=pair
        if k=="t":return torch.from_numpy(data[x].copy())
        if k=="s":return data[x][()]
        if k=="a":return data[x].copy()
        if k=="d":return {a:get(b)for a,b in x}
        if k=="p":return x
        items=[get(t)for t in x]
        if k=="tuple":return tuple(items)
        if k=="list":return items
        return ALLOWED[k](*items)
    return get(json.loads(data["structure"].tobytes()))


def write(path,model,state,world,info):
    assert state.ticks==world.time
    packed=pack((model,state,world.recall(),info))
    mark=stamp(packed)
    def save(p):
        with p.open("xb")as f:
            np.savez_compressed(f,**packed)
    if not path.exists():
        atomic(path,save)
    assert mark==stamp(read(path))
    return mark


def read(path):
    assert path.is_file() and path.resolve()==path and path.stat().st_size<5000000
    with np.load(path,allow_pickle=False)as saved:
        return {k:saved[k]for k in saved.files}


def resume(path,model,mark,atlas):
    values=read(path)
    assert stamp(values)==mark
    source,state,record,info=unpack(values)
    assert source==model and state.ticks==record["time"]
    assert stamp(pack((source,state,record,info)))==mark
    return state,Room.restore(atlas,record),info
