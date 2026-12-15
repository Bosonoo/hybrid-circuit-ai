"""BN1. Same whole messages in adjacent or interleaved order."""
from pathlib import Path
import argparse
import hashlib
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from binding_book import LessonPool,ORDER,Codec,books,POOL,Q
from pulse_world import make,STEPS as ORIGINAL,NAMES,setup,clock,fit,digest,size
from world_fit import engine,loss

STEPS = 12000
SOURCE = WORK/"PW1R_initial.pt"
TAGS = tuple("BN1"+t for t in ORDER)


def restore():
    roots = torch.load(SOURCE,map_location="cpu",weights_only=True)
    assert set(roots)==set(NAMES)
    def active(n):
        model = make(n)
        assert set(roots[n])=={"old","tensors"}
        model.load_state_dict(roots[n]["tensors"],strict=True)
        assert digest(model.state_dict())==roots[n]["old"]
        return model
    active.allowed = NAMES
    return active


def record(seed,verify):
    c = Codec()
    before = restore()
    hashes = {n:digest(before(n).state_dict()) for n in NAMES if int(n[1])==seed}
    for n,v in hashes.items():
        source = load_json(HERE/"results"/"PW1"/f"PW1_{n}_result.json")["model"]
        assert source["model_parent"]==v and source["updates"]==ORIGINAL
    panels = {k:d["inputs"] for k,d in books(c,seed).items()}
    info = dict(seed=seed,steps=STEPS,parents={k:v[:32] for k,v in hashes.items()},
                vocab=c.hash,panels=panels)
    values = {}
    for mode in ORDER:
        # Lesson generation checks both orders and reference answers in the first pass.
        pool = LessonPool(c,seed,mode,verify=mode=="A")
        assert len(pool.buf)==POOL
        h = hashlib.blake2b(digest_size=16)
        for i in range(STEPS):
            last = pool.step(i,h,"cpu")
        values[mode] = dict(pool=pool.hash,practice_count=pool.live,practice=h.hexdigest(),
                            last=digest(dict(last=last[:,:,:Q].clone()))[:32])
    a,b = values.values()
    assert a["pool"]!=b["pool"] and a["practice"]!=b["practice"]
    assert a["practice_count"]==b["practice_count"]
    info["orders"] = values
    fn = f"BN1_input_{seed}_result.json"
    if verify:
        assert info==load_json(HERE/"checks"/"BN1"/fn)
    else:
        save_json(WORK/fn,info)
    print(seed,"both lesson orders, independent grammar check and complete practice recorded",flush=True)


def check(device):
    factory = restore()
    c = Codec()
    a,b = [LessonPool(c,1,k,80,True) for k in ORDER]
    assert a.live==b.live
    sizes = [size(factory(n)) for n in NAMES]
    assert max(sizes)/min(sizes)<1.01
    for n in NAMES[:4]:
        model = factory(n).to(device)
        start = digest(model.state_dict())
        x = a.step(7,hashlib.blake2b(),device)
        y = b.step(11,hashlib.blake2b(),device)
        run = engine(model,x.clone(),device=="cuda")
        run(x)
        cost = run(y)
        grads = {k:v.grad.clone() for k,v in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        val = loss(model,y)
        val.backward()
        torch.testing.assert_close(val,cost,atol=.0001,rtol=.0001)
        assert start==digest(model.state_dict())
        for k,v in model.named_parameters():
            assert v.grad is not None and v.grad.isfinite().all() and v.grad.abs().amax()>0,k
            torch.testing.assert_close(v.grad,grads[k],atol=.0004,rtol=.002)
        print(n,size(model),sum(x.numel() for x in model.rest(1)),device,"both orders checked",flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs",nargs="+")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--seed",type=int,choices=(1,2,3))
    a = p.parse_args()
    setup()
    if a.runs in (["record"],["verify"]):
        for i in ([a.seed] if a.seed else [1,2,3]):
            record(i,a.runs==["verify"])
    elif a.runs==["check"]:
        check(a.device)
    else:
        c = Codec()
        factory = restore()
        for label in a.runs:
            mode,n = label[:1],label[1:]
            assert n in NAMES and mode in ORDER
            print(clock(),label,"building stream",flush=True)
            pool = LessonPool(c,int(n[1]),mode)
            fit(n,c,pool,a.device,a.device=="cuda","BN1"+mode,STEPS,factory,3.)


if __name__=="__main__":
    main()
