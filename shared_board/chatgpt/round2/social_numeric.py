"""Q1 arithmetic check. Compare the same inputs and learning rule at different precisions."""
from pathlib import Path
import argparse
import hashlib
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import HERE,WORK,load_json,save_json,W,L
from social_fit import School,feed,Q,Spoken,clock,setup
from alias_model import base
from consolidate import basis
from pulse import update,BANKS,KEYS

PATH = HERE/"checks"/"Q1_numeric.json"


def block(k,g,y,size):
    past = None
    out = []
    for v in zip(*(x.split(size,dim=2) for x in (k,g,y))):
        current,past = update(*v,past,True)
        out.append(current)
    return torch.cat(out,2)


def precise(k,g,y):
    k,g,y = k.double(),g.double(),y.double()
    dot = k @ k.transpose(-1,-2)
    # By forward substitution each change is the gated discrepancy
    # between this target and projections of all preceding changes.
    delta = torch.linalg.solve_triangular(g*dot,g*y,upper=False,unitriangular=True)
    return dot.tril() @ delta


def error(a,b,prior):
    a,b = a.double()+prior,b+prior
    return [float(x.abs().max()) for x in (a[...,:W*L]-b[...,:W*L],
                  a[...,W*L:].tanh()-b[...,W*L:].tanh())]


@torch.inference_mode()
def measure(d,c,ds,name,device):
    net,info = base(name,c,device,"I1")
    weights = net.eval().physical()
    out = dict(practice=info["practice"],panels={})
    for mode in ("chat","mix"):
        h = hashlib.blake2b(digest_size=12)
        q = feed(mode,ds.sample(mode,3200,int(name[1]),h))[0][:,:,:Q]
        msg,value,_ = net.encode(q,weights)
        v = net.think(msg,params=weights[1])[0]
        n,t = v.shape[:2]
        assert (n,t)==(40,24)
        raw = net.plastic(v).reshape(n,t,BANKS,KEYS+1).transpose(1,2)
        k,g = F.normalize(raw[...,:KEYS],dim=-1),raw[...,KEYS:].sigmoid()
        old = basis(k) @ net.slow
        y = value-old
        correct = precise(k,g,y)
        out["panels"][mode] = dict(batch=h.hexdigest(),values={
            str(s):error(block(k,g,y,s),correct,old) for s in (1,6,24)})
    return out


def verify(path=PATH):
    all_runs = load_json(path)
    for arm in "CG":
        for j in "123":
            name = arm+j
            row = all_runs["rows"][name]
            for tag,trial in row["panels"].items():
                assert trial["batch"]==all_runs["rows"]["C"+j]["panels"][tag]["batch"]
                parts = "  ".join(" ".join(f"{v:.2e}" for v in trial["values"][k]) for k in ("1","6","24"))
                print(name,tag,parts)
        hi = max(max(y["values"]["6"]) for name,x in all_runs["rows"].items() if name[0]==arm
                 for y in x["panels"].values())
        print(arm,"PASS" if hi<1e-4 else "FAIL","max",hi)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure",action="store_true")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    if a.measure:
        setup(a.device)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        d = load_json(WORK/"practice.json")
        c = Spoken(d)
        # Retain the original synthetic arithmetic fixture. No optimisation
        # was performed. The later practice excludes an old reserve form.
        from social_course import FORMS,Practice
        legacy = tuple(s.replace("Let me introduce my {p}, {x}.","I have a {p} called {x}.")
                       for s in FORMS["animal"])
        ds = School(d,c,a.device,practice=lambda a,b:Practice(a,b,dict(FORMS,animal=legacy)))
        out = dict(started=clock(),source="I1",batches="Chat and mix, update 3200, 40 x 24",
                   fields=["maximum absolute spelling error","maximum absolute returned word signal error"],
                   blocks=[1,6,24],threshold=.0001,rows={})
        for arm in "CG":
            for i in "123":
                key = arm+i
                out["rows"][key] = measure(d,c,ds,key,a.device)
        out["ended"] = clock()
        save_json(PATH,out)
    verify()
