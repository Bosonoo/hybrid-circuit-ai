"""R3SLOW. New process per day. Only the slow projection crosses days."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from slow_contact import (CODE,HOME,OUT,K,M,TAGS,Individual,verify,save,digest,signature,
                          qnormalize,latent,change,SITES)
from slow_visits import SALTS,N,batch,keep,cross
from topic_session import converse

COUNT=len(SALTS)*N*2


def private(folder):
    expected=(HOME/CODE).resolve()
    assert not expected.is_relative_to(HERE.parents[2])
    if folder is not None:
        assert folder.resolve().is_relative_to(expected) and folder.is_dir()
    return expected


def store(path,matrix):
    # Data only, no pickled Python objects. One independent matrix per lane.
    import numpy as np
    assert matrix.shape==(COUNT,K,M)
    assert matrix.isfinite().all()
    np.save(path,matrix.detach().cpu().contiguous().numpy(),allow_pickle=False)


def read(path):
    import numpy as np
    with path.open("rb") as f:
        a=np.load(f,allow_pickle=False)
        assert a.dtype==np.float32 and a.shape==(COUNT,K,M)
        assert not f.read()
    return torch.from_numpy(a)


def present(session,days):
    outputs=[]
    for records in zip(*days,strict=True):
        questions=[u[0] for u in records]
        heard,stops,converted=session.respond(questions)
        outputs.append(dict(lines=heard,caps=stops,incoming=converted,prompts=signature(questions),
                            route=session.state[9].tolist()))
    return outputs


def raw_first(s):
    # Flat vs decorrelated keys see identical fast state on the first
    # day since all slow weights are zero until the first night.
    model=s.model
    keys=qnormalize(s.state[19],torch.eye(K,device=s.dev))
    target=latent(s.state[13],s.state[6].view(COUNT,SITES,6144),model.basis,model.alphabet)
    used=keys.square().sum(-1)>.1
    return change(model.weight,keys,target*used[:,:,None])


def vector(state):
    return signature([digest(q) for q in state])


def dayfile(root,arm,day):
    return root/(arm+str(day)+".npy")


@torch.inference_mode()
def phase(tag,dev,folder,day):
    assert day in (1,2,3)
    private(folder)
    begin=int(time.time())
    samples=batch(day)
    s=Individual(tag,COUNT,dev)
    white=s.model.white
    order=[cross(i) for i in range(COUNT)]
    empty=vector(s.state)
    def prepare(arm,matrix):
        s.model.mode=arm
        s.model.white=torch.eye(K,device=dev) if arm=="raw" else white
        s.replace(matrix.to(dev))
        assert vector(s.state)==empty
    data=dict(tag=tag,day=day,initial=empty,tests={},started=begin)
    tests=data["tests"]
    zeros=torch.zeros_like(s.model.weight)
    if day==1:
        assert not any(folder.glob("*.npy"))
        tests["awake"]=present(s,samples)
        raw=raw_first(s)
        data["raw_written"]=digest(raw)
        store(dayfile(folder,"raw",1),raw)
        # Keep the full-state comparator in this process. It never
        # personalises the projection and exports no activations.
        snapshot=[v.clone() for v in s.state]
        data["update"]=s.rest()
        store(dayfile(folder,"main",1),s.model.weight)
        prepare("main",zeros)
        for z,q in zip(s.state,snapshot,strict=True):
            z.copy_(q)
        tests["full2"]=present(s,batch(2))
        tests["full3"]=present(s,batch(3))
    else:
        # Only the selected individual's matrix changes. No field of
        # a previous state is available to the cold process.
        prior=read(dayfile(folder,"main",day-1))
        data["loaded"]=digest(prior)
        prepare("main",prior)
        tests["main"]=present(s,samples)
        if day==2:
            data["update"]=s.rest()
            store(dayfile(folder,"main",2),s.model.weight)
            prepare("main",prior[order])
            data["donor"]=digest(s.model.weight)
            data["exchanged"]=digest(s.model.weight[order])
            tests["cross"]=present(s,[v[:8] for v in samples])
            for alt in ("letters","native"):
                prepare(alt,prior)
                tests[alt]=present(s,[v[:8] for v in samples])
        prepare("main",zeros)
        tests["blank"]=present(s,[v[:8] for v in samples])
        other=read(dayfile(folder,"raw",day-1))
        data["raw_loaded"]=digest(other)
        prepare("raw",other)
        tests["raw"]=present(s,samples)
        if day==2:
            data["raw_update"]=s.rest()
            data["raw_written"]=digest(s.model.weight)
            store(dayfile(folder,"raw",2),s.model.weight)
        else:
            # Identical active overwrite prelude followed by 48 turns.
            preserved=[w for salt in SALTS for w in keep(salt)]
            data["hold"]={}
            for label,values in (("main",prior),("blank",zeros)):
                prepare("main",values)
                data["hold"][label]=converse(s.stream,preserved,details=True)[0]
    data["ended"]=int(time.time())
    save(folder/("day"+str(day)+".json"),data)
    print(tag,day,list(tests),data["ended"]-begin,flush=True)


def run(tag,dev):
    verify(int(tag[-1]))
    dest=OUT/CODE/(tag+"_test.json")
    if dest.is_file():
        print(tag,"already recorded",flush=True)
        return
    root=private(None)
    root.mkdir(parents=True,exist_ok=True)
    docs=[]
    with tempfile.TemporaryDirectory(dir=root) as d:
        path=Path(d)
        for day in (1,2,3):
            subprocess.run([sys.executable,"-I","-B","-u",str(Path(__file__).resolve()),
                 "--tag",tag,"--device",dev,"--folder",d,"--day",str(day)],check=True)
            file=path/("day"+str(day)+".json")
            docs.append(json.loads(file.read_text()))
            file.unlink()
            if day==2:
                for arm in ("main","raw"):
                    dayfile(path,arm,1).unlink()
            assert set(path.iterdir())=={dayfile(path,arm,min(day,2)) for arm in ("main","raw")}
    save(dest,dict(tag=tag,days=docs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--day",type=int)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--folder",type=Path)
    cli.add_argument("--tag",choices=TAGS)
    cli.add_argument("--jobs",nargs="*",choices=TAGS,default=[])
    op=cli.parse_args()
    torch.set_num_threads(1)
    if op.day:
        assert op.folder is not None and op.tag
        phase(op.tag,op.device,op.folder,op.day)
    for name in op.jobs:
        run(name,op.device)
