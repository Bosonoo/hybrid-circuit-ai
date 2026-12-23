"""CUEBOOKR. Rebuild the same reader before varying contact timing.

Use an isolated, verified archive. No newly fitted weights are inputs.
"""
from pathlib import Path
import sys
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_wire as w
import cuebook_gate as g
import cuebookr_read as r
import cuebookr_fit as learn
import cuebook_memory as m


def context(root,device):
    info=w.prepare(root,device)
    seed=info["seed"]
    assert info["weights"]==w.PARENTS[seed-1]
    cfg=w.read(root/"cue.json")
    assert cfg["seed"]==seed and cfg["base"]==w.digest(root/"manifest.json")
    assert all(w.digest(root/k)==v for k,v in cfg["files"].items())
    data=m.fetch(root/"optical.npz")
    assert w.stamp(m.direct(data))==cfg["inputs"]
    return info,dict(actor="onceballadlarge",stream=cfg["inputs"],methods=w.digest(root/"cue.json")),data


def run(root,device,mode):
    assert sys.flags.isolated and not sys.flags.optimize and mode in ("verify","smoke","train","exam","replay")
    assert device=="cpu" or (device=="cuda"and sys.platform=="linux")
    info,origin,data=context(root,device)
    i=info["seed"]
    if mode=="verify":
        print(i,origin["stream"],flush=True)
        return
    w.disk(root)
    net=w.build(root,info,device,False).requires_grad_(False).eval()
    path=root/"course_aligned"
    p=root/"cuebook"
    record=w.read(path/"fit.json")
    pre=w.read(path/"pre.json")
    assert record["witness"]==pre["witness"] and record["updates"][:10]==pre["updates"][-10:]
    assert record["saved"]==360 and record["method"]["parent"]==w.flat(net)
    assert record["method"]["input"]==w.digest(root/"manifest.json")
    w.load_flat(path/"editable.f32",w.select(net),w.CHANGE,record["trained"])
    assert w.flat(net,w.select(net))==record["method"]["immutable"]
    origin["author"]=w.digest(path/"fit.json")
    gate,practice=g.load(p,data,net,origin)
    g.select(p,gate,practice,"learned")
    output=root/"cuebookr"
    prior=r.provenance(p)
    if mode in ("train","smoke"):
        x,y=w.stream(root,"aligned",device)
        learn.train(output,i,net,gate,data,x,y,prior,mode=="smoke",lambda:w.disk(root))
    else:
        r.read(output,net,gate,data,w.read(root/"queries.json"),i,prior,mode,device,p,lambda:w.disk(root))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
