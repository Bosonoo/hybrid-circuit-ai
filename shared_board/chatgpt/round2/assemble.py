"""Join only the trained retinal tensors to the existing word and hand weights."""
from pathlib import Path
import argparse
import sys
import hashlib
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from train import setup,clock,put
from companion import Companion,Session,Spoken,load


def digest(params):
    h = hashlib.sha256()
    for k,v in sorted(params.items()):
        h.update(repr((k,str(v.dtype),tuple(v.shape))).encode())
        h.update(v.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def parts(name,c,base):
    def read(prefix):
        obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
        assert obj["meta"]["name"]==name
        return obj["model"],obj["meta"]
    raw,b = read(base)
    eye,e = read("E1")
    net = Companion(name[0],c,int(name[1]))
    extra = {k:v for k,v in eye.items() if k.startswith("retina.")}
    assert extra and not raw.keys()&extra.keys()
    shared = [k for k in raw if k.startswith(("hand.","to_hand.","command.")) or
              k in ("ink.request","ink.log_gain")]
    assert shared and all(torch.equal(eye[k],raw[k]) for k in shared)
    net.load_state_dict({**raw,**extra},strict=True)
    assert net.retina.threshold.item()>0
    n = sum(p.numel() for p in net.parameters())
    state = sum(t.numel() for t in net.start(1))
    assert n==b["total"]+e["trainable"]
    assert state==b["state"]+sum(t.numel() for t in net.retina.start(1))
    assert torch.equal(net.ink.request,eye["ink.request"])
    assert net.start(1).program.shape[1]==1408
    assert not net.slow.any()
    # Metadata is never fed to the transition.
    meta = dict(name=name,base=base,started=clock(),total=n,state=state,trainable=0,updates=0,
                practice=b["practice"],parent=b["practice"],
                front=b["practice"],retinal=e["practice"],bank=e["bank"],
                shared=len(shared),added=len(extra),body_hash=digest(raw),eye_hash=digest(extra),
                model_hash=digest(net.state_dict()))
    return net.eval(),meta


@torch.inference_mode()
def check(net,c):
    n = 4
    system = Session(net,c)
    zero = torch.zeros(n,128,128)
    m = zero.clone()
    m[:,6:9,11:14] = -.8
    s = net.start(n)
    hand = torch.zeros(n,2)
    for _ in range(3):
        _,_,_,s = system.advance(hand,s,m)
    # Full and analytic blank limits must agree even following visual activity.
    a = system.advance(hand,s,None)
    b = system.advance(hand,s,zero)
    g = system.advance(hand,s,zero[...,None].expand(-1,-1,-1,3))
    for u,v in zip((*a[:3],*a[-1]),(*b[:3],*b[-1])):
        torch.testing.assert_close(u,v,atol=1e-5,rtol=1e-5)
    for u,v in zip((*g[:3],*g[-1]),(*b[:3],*b[-1])):
        torch.testing.assert_close(u,v,atol=2e-5,rtol=2e-5)
    t,e = system.observe(["An example."]*n,s)
    assert t.state.image is s.image and t.state.age is s.age
    nv = system.advance(hand,t.state,m)[3]
    assert nv.matrix is t.state.matrix and nv.page is t.state.page and nv.voltage is t.state.voltage
    assert nv.age.min()==4
    assert not any(p.requires_grad for p in net.parameters())


def assemble(base="F1R",prefix="I1",only_check=False,seeds="123"):
    c = Spoken(load_json(WORK/"practice.json"))
    for s in seeds:
        items = []
        for arm in "CG":
            name = arm+s
            net,meta = parts(name,c,base)
            check(net,c)
            items.append(meta)
            if not only_check:
                stem = f"{prefix}_{name}"
                path = WORK/(stem+".pt")
                if path.exists():
                    prior,old = load(name,c,"cpu",prefix)
                    assert digest(prior.state_dict())==meta["model_hash"]==old["model_hash"]
                    meta = old
                else:
                    put(net,stem,meta)
                    restored,verify = load(name,c,"cpu",prefix)
                    assert verify==meta and digest(restored.state_dict())==meta["model_hash"]
                save_json(WORK/f"{stem}_assembly_result.json",meta)
            print(name,meta["total"],meta["state"],meta["shared"],meta["added"],"checked")
        a,b = items
        assert abs(a["total"]/b["total"]-1)<.01
        for k in ("front","retinal","bank"):
            assert a[k]==b[k]


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base",default="F1R")
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--seeds",nargs="+",choices=tuple("123"),default=list("123"),
                    help="Assemble available pairs early. The report requires all three pairs.")
    args = ap.parse_args()
    setup("cpu")
    assemble(args.base,only_check=args.check,seeds=args.seeds)
