"""BOOKSTAND equivalence examiner. The display and registers stay outside the bundle."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import os
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookstand_cell as policy
import linotype_run as original
import keyway_world as surface
from linotype_run import w,room,test,r,actor,c
from linotyper_run import setup

COUNT=96


def scripts():
    names=("bookstand_cell","bookstand_run","linotyper_cell","linotyper_run","linotype_cell","linotype_world",
           "linotype_run","marquee_cell","seafold_read","knotwork_cell","cuebook_memory","cuebookr_cell",
           "keyway_cell","galley_cell","penrest_cell","foldoutr_cell","book_cell","refrain_cell","longview_cell",
           "scriptorium_cell","keyway_world","porthole_cell","keywayr_cell")
    return {k:w.digest(Path(__file__).resolve().parent/(k+".py"))for k in names}


def checksum(s,p):
    # The simulation, frame cache, outcomes and expected text are not part
    # of the agent state. The calibration and body voltages are.
    a=original.payload(s,p,{})
    a.pop("control")
    state=dict(hand=list(map(int,s.pen[5:])),brain=list(map(int,s[3:])))
    return w.stamp([original.stamp(a),state]),sum(v.size for v in a.values())+len(s.pen[5:])+len(s[3:])


def examine(net,atlas,pair,v):
    n,row,_,case=v
    p=test.Page(atlas,case,row[-1],False)
    live=net.birth(pair)
    baseline,_=checksum(live,p)
    frame=p.frame().copy()
    seen=net.sensor.see(frame,0,pair)
    assert seen is not None
    # A counterfactual environment changes all hidden targets while the
    # initially observed light and all model states are fixed.
    changed=test.Page(atlas,case,row[-1],False)
    changed.wish="a different test"
    changed.message="changed"
    changed.mapping=changed.mapping[::-1]
    other=net.birth(pair)
    trial=sha256()
    pieces=[]
    for t in range(COUNT):
        rgb=p.frame()
        before=live
        cmd,live=net.tick(rgb,live)
        alt,other=net.tick(rgb.copy(),other)
        assert np.array_equal(alt,cmd)
        if before.proposals!=live.proposals:pieces.append(live.code)
        trial.update(cmd.tobytes())
        p.step(cmd)
        trial.update(bytes((p.down,p.edge+1)))
    end,width=checksum(live,p)
    assert end==checksum(other,changed)[0]
    result,invalid,prior,after=actor.respond(c.One(net.clock.net),net.readout,[seen],net.mask)
    assert result[0][:len(pieces)]==pieces
    return dict(index=n,initial=baseline,sensor=r.signal(seen),draft=w.stamp(result[0]),pieces=len(result[0]),
          blocked=invalid[0],prior=r.fingerprint(prior),after=r.fingerprint(after),tested=COUNT,
          actions=trial.hexdigest(),body=end,values=width,proposed=w.stamp(pieces),count=len(pieces))


def files(root):
    return root/"policy.npz",root/"seal.json"


def save(h,p,a,i):
    net,atlas,pair,info=setup(h,a,i)
    alphabet=(h/"v2books/edition1/alphabet.json").read_bytes()
    assert sha256(alphabet).hexdigest()==w.ALPHABET
    values=policy.encode(net,pair,alphabet,a,i)
    seals=policy.signatures(values)
    weights,receipt=files(p)
    if not weights.exists():
        room.wait_disk(h)
        with weights.open("xb")as f:np.savez(f,**values)
    with np.load(weights,allow_pickle=False)as data:assert seals==policy.signatures(dict(data))
    identity=dict(actor=a,seed=i,params=policy.count(net),source=info,arrays=len(values),tiles=seals,
                  amount=sum(v.size for v in values.values()),policy=w.digest(weights),size=weights.stat().st_size,
                  code=scripts(),archive=1)
    r.keep(receipt,identity,False)
    return net,atlas,pair,identity


def open_only(p):
    weights,receipt=files(p)
    info=w.read(receipt)
    assert info["code"]==scripts()
    try:policy.restore(weights,"0"*64)
    except ValueError as e:assert str(e)=="wrong policy checksum"
    else:raise AssertionError("unexpectedly trusted an invalid seal")
    net,pair,a,i=policy.restore(weights,info["policy"])
    assert (a,i)==(info["actor"],info["seed"])and policy.count(net)==info["params"]
    return net,pair,info


@torch.inference_mode()
def run(h,a,i,phase):
    assert not sys.flags.optimize and sys.flags.isolated and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert a in policy.ACTORS and i in (1,2,3) and phase in ("build","restore")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=h/("v2bookstand"+a+str(i))
    start=monotonic()
    room.wait_disk(h)
    if phase=="build":
        root.mkdir(exist_ok=True)
        net,atlas,pair,info=save(h,root,a,i)
    else:
        net,pair,info=open_only(root)
        atlas,_=surface.atlas(h)
    ready=monotonic()-start
    face=info["source"]["eye"]["face"]
    visits=[v for v in test.visits(face)if v[2]=="ordinary"]
    assert len(visits)==24
    data=dict(actor=a,seed=i,policy=info["policy"],receipt=w.digest(files(root)[1]),cases=test.digest(visits),
              width=net.clock.buf.size(1),panels={})
    print(a,i,phase,info["size"],info["params"],round(ready,3),flush=True)
    for n in (range(24)if phase=="build"else reversed(range(24))):
        v=visits[n]
        data["panels"][str(n)]=examine(net,atlas,pair,v)
        if n==0:data["full"]=original.play(net,atlas,pair,v,None,False)
    if phase=="restore":assert w.read(root/"build.json")["proof"]==data
    path=root/(phase+".json")
    if path.exists():assert w.read(path)["proof"]==data
    else:w.write(path,dict(proof=data,seconds=monotonic()-start,ready=ready))
    print(a,i,phase,len(data["panels"]),data["full"]["ticks"],round(monotonic()-start,2))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
