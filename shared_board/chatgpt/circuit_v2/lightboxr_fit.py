"""LIGHTBOXR. Change 36 of the original 72 additional practice faces only."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lightbox_fit as first
from lightbox_fit import (BASE,WIRES,BATCH,STEPS,SEED,signature,digest,receipt,mark,new,
    batch,train,assign,store,atlas)

ADDED="166c58b30283b1681c6973e5fa4d4a77ba1b2c59baaf3f616396125e264d7bd1"


def inputs(root):
    base=first.inputs(root)
    extra=root/"v2lightboxrpractice"
    doc=json.loads((extra/"settings.json").read_bytes())
    x=np.load(extra/"faces.npy",allow_pickle=False)
    assert mark(x.tobytes())==ADDED==doc["sha256"]
    assert x.shape==(12,95,16,8) and doc["anchor"]=="ms"
    assert {k["family"] for k in doc["sources"]}=={"LTYPE","LTYPEB","OCRAEXT","msgothic"}
    base[3::2]=torch.from_numpy(x).repeat(3,1,1,1).float()/255.
    return base


def config(i,wire):
    out=first.config(i,wire)
    out.update(introduced=ADDED,take="slots 3+2k across 0 to 35",repeat=3)
    out["programs"].update({k:receipt(k) for k in ("lightboxr_fit","lightboxr_raster")})
    return out


def directory(root,i):
    return root/("v2lightboxrfit"+str(i))


def fit(root,i):
    folder=directory(root,i)
    folder.mkdir(exist_ok=True)
    bank=inputs(root)
    want={w:config(i,w) for w in WIRES}
    p=folder/"settings.json"
    if not p.exists():
        store(p,want)
    assert json.loads(p.read_bytes())==want
    before=None
    for wire in WIRES:
        end=folder/(wire+".json")
        if not end.exists():
            store(end,train(bank,i,wire,folder,want[wire]))
        z=json.loads(end.read_bytes())
        assert z["config"]==signature(want[wire]) and z["sha"]==digest(folder/(wire+".f32"))
        assert before is None or before==z["practice"]
        before=z["practice"]
        print(i,wire,want[wire]["count"],z["updates"][-1],round(z["seconds"],1),flush=True)


def restored(root,i):
    folder=directory(root,i)
    want={w:config(i,w) for w in WIRES}
    assert json.loads((folder/"settings.json").read_bytes())==want
    proof={}
    weights_by_wire={}
    seen=set()
    for wire in WIRES:
        net,_=new(i,wire)
        record=json.loads((folder/(wire+".json")).read_bytes())
        assert record["config"]==signature(want[wire]) and record["repeated"]==10
        path=folder/(wire+".f32")
        assert digest(path)==record["sha"]
        assign(path,net)
        proof[wire]=record["sha"]
        weights_by_wire[wire]=net.eval().requires_grad_(False)
        seen.add(record["practice"])
    assert len(seen)==1
    return weights_by_wire,proof


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("i",type=int,choices=(1,2,3))
    fit(**vars(cli.parse_args()))
