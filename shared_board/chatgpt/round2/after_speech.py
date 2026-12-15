"""B1v. Compare trace onset with and without one pressure level from speech."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_extra import FRESH,from_package,MouseStream,Spoken,setup,clock,NAMES
from sequence import B,History,Carry,names,world,TELL,CORRECT
from contact_model import DRIVES
from lessons import HERE,WORK,load_json,save_json
from v10_world import referee,BLOBS

SETS = {"repeat":FRESH,"held":(508341,928811)}
MODES = "ABZT"


class Recorder(Carry):
    def __init__(self,system,incoming):
        super().__init__(system,incoming)
        self.idx = system.net.hand.width+DRIVES
        self.first_motion = incoming.motion[:,self.idx].clone()
        self.change = torch.zeros((),dtype=torch.bool,device=self.first_motion.device)
        self.frames = hashlib.blake2b(digest_size=12)
        self.positions = hashlib.blake2b(digest_size=12)
        self.move = self.press = self.active = 0

    def __call__(self,frames,on,off,worlds):
        if self.t<48:
            self.frames.update(frames.tobytes())
            self.positions.update(np.asarray([v.pos for v in worlds],np.float32).tobytes())
        go,v,pen = super().__call__(frames,on,off,worlds)
        self.change.logical_or_(self.state.motion[:,self.idx].ne(self.first_motion).any())
        self.move += int(go.sum())
        self.press += int(pen.sum())
        self.active += int((np.linalg.norm(v,axis=1)>0.).sum())
        return go,v,pen

    def receipt(self):
        assert not self.change.item() and self.t==900
        return dict(frame=self.frames.hexdigest(),position=self.positions.hexdigest(),
                    combined=self.first.hexdigest(),moved=self.move,contacts=self.press,
                    nonzero=self.active,constant=True,ticks=self.t)


def replace(st,i,level):
    v = st.motion.clone()
    v[:,i] = level
    result = st._replace(motion=v)
    for k,a,b in zip(st._fields,st,result,strict=True):
        if k=="motion":
            assert torch.equal(b[:,i],level)
            assert torch.equal(a[:,:i],b[:,:i]) and torch.equal(a[:,i+1:],b[:,i+1:])
        else:
            assert a is b
    return result


def prepare(system,name,c,d,salt):
    rng = np.random.default_rng([salt,int(name[1])])
    a = rng.integers(3,size=B)
    new = (a+rng.integers(1,3,size=B))%3
    rng.integers(1,3,size=B)  # original U also allocates the next colour here
    values = names(rng,c,d)
    user = History(system)
    user.hear([f"My dog is called {v}." for v in values])
    user.hear(world.colour_lines(TELL,a))
    user.hear(world.colour_lines(CORRECT,new))
    st = user.state
    fresh = system.net.start(B)
    i = system.net.hand.width+DRIVES
    level = st.motion[:,i].clone()
    empty = fresh.motion[:,i].clone()
    assert not empty.any() and (level>=0).all() and (level<=1).all()
    return dict(A=st,B=fresh,Z=replace(st,i,empty),T=replace(fresh,i,level)),level,user.hash.hexdigest()


@torch.inference_mode()
def evaluate(vd,name,d,device):
    c = Spoken(d)
    net,meta = from_package("J2R")(name,c,device,"J2R")
    system = MouseStream(net,c)
    prior = load_json(HERE/"results"/"B1"/f"B1u_{name}_sequence_result.json")
    assert prior["meta"]==meta and prior["bench"]==FRESH[1] and prior["blobs"]==BLOBS
    samples = {}
    for panel,(salt,bench) in SETS.items():
        states,level,inputs = prepare(system,name,c,d,salt)
        outcomes = {}
        for k in MODES:
            st = states[k]
            stage = Recorder(system,st)
            versions = tuple(v._version if not v.is_inference() else None for v in st)
            before = tuple(v.clone() for v in st)
            result = vd.run_bench(stage,B=B,T=900,seed=bench)
            assert all(torch.equal(a,b) for a,b in zip(st,before,strict=True))
            assert versions==tuple(v._version if not v.is_inference() else None for v in st)
            outcomes[k] = dict(vision=result,**stage.receipt())
            if panel=="repeat" and k=="A":
                assert result==prior["vision"]
            print(clock(),name,panel,k,"recorded",flush=True)
        samples[panel] = dict(salt=salt,bench=bench,inputs=inputs,level=level.tolist(),outcomes=outcomes)
    save_json(WORK/f"B1v_{name}_result.json",dict(meta=meta,blobs=BLOBS,samples=samples),compact=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+",choices=NAMES)
    ap.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    a = ap.parse_args()
    setup(a.device)
    vd = referee()
    d = load_json(WORK/"practice.json")
    for name in a.names:
        evaluate(vd,name,d,a.device)
