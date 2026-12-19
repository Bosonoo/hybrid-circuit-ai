"""DIODER. Hold fixed the listener or the update rule at a time."""
from pathlib import Path
import argparse
import json
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import diode_world
from dioder_train import FIT_PREFIXES
from diode_eval import language,core,compare,get
from diode_train import base,mounted,digest,setup
from parcel_world import mark

MODES=("both","newgate","listener","prior")
SEEDS={"replica":diode_world.SEED,"repeat":846371}


def decks(split):
    # The original world consumes a deterministic local RNG.
    saved=diode_world.SEED
    try:
        diode_world.SEED=SEEDS[split]
        result={k:diode_world.panel(i) for i,k in enumerate(("old","new"))}
    finally:
        diode_world.SEED=saved
    assert torch.equal(result["old"][0][:,:10],result["new"][0][:,:10])
    assert torch.equal(result["old"][1],result["new"][1])
    return result


def assemble(root,form,seed,mode,wait):
    assert mode in MODES
    net,origin=base(root,form,seed)
    prior,before,old=get(root,form,seed,"future",0)
    assert origin==before
    if mode=="prior":
        return prior,origin,origin,old
    d=root/("v2dioderschool"+form.lower()+str(seed))
    end=time.monotonic()+wait
    while not (d/"result.json").is_file():
        if time.monotonic()>=end:
            raise RuntimeError("waiting for DIODER")
        time.sleep(8)
    sha=digest(d/"u1200.pt")
    assert sha==json.loads((d/"result.json").read_bytes())["sha"]
    cp=torch.load(d/"u1200.pt",weights_only=True,map_location="cpu")
    assert cp["config"]["origin"]==origin and cp["steps"]==1200
    unchanged=net.state_dict()
    changed={k for k,v in cp["net"].items() if not torch.equal(v,unchanged[k])}
    assert changed=={k for k in unchanged if k.startswith(FIT_PREFIXES)}
    if mode in ("listener","both"):
        net.load_state_dict(cp["net"])
    gate=prior.contact.state_dict() if mode=="listener" else cp["level"]
    return mounted(net,gate,form),origin,(origin if mode=="newgate" else sha),(old if mode=="listener" else sha)


@torch.inference_mode()
def run(root,cases,history,form,seed,mode,wait):
    setup(seed)
    net,origin,eyes,policy=assemble(root,form,seed,mode,wait)
    old=core(net,history)
    for split,inputs in cases.items():
        folder=root/("v2dioder"+split+mode+form.lower()+str(seed))
        folder.mkdir()
        start=time.monotonic()
        outputs=[]
        with (folder/"attempts.jsonl").open("x") as out:
            for name,stuff in inputs.items():
                resp=compare(net,*stuff,name,mode)
                for record in resp:
                    out.write(json.dumps(record,allow_nan=False)+"\n")
                out.flush()
                outputs.extend(resp)
                print(form,seed,mode,split,name,*[resp[-1][k] for k in ("all_six","after","exact_all","positive")],
                      round(time.monotonic()-start,2),flush=True)
        evidence=dict(form=form,seed=seed,mode=mode,split=split,case_seed=SEEDS[split],
                      origin=origin,listener=eyes,permission=policy,program=digest(Path(__file__)),
                      evaluate=digest(Path(__file__).with_name("diode_eval.py")),
                      masks={k:[mark(x.numpy()) for x in t] for k,t in inputs.items()},
                      baseline=old,branches=outputs,elapsed=time.monotonic()-start)
        if split=="replica" and mode=="prior":
            copy=json.loads((root/("v2diodefuture"+form.lower()+str(seed))/"score.json").read_bytes())
            assert old==copy["baseline"] and copy["masks"]==evidence["masks"]
            assert [{**r,"mode":"future"} for r in outputs]==copy["branches"]
        with (folder/"score.new").open("x") as fp:
            json.dump(evidence,fp,allow_nan=False)
        (folder/"score.new").rename(folder/"score.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--wait",type=int,default=0)
    p.add_argument("--forms",nargs="+",choices=("PD4","GP4"),default=("PD4","GP4"))
    p.add_argument("--seeds",type=int,nargs="+",choices=(1,2,3),default=(1,2,3))
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    p.add_argument("--splits",nargs="+",choices=tuple(SEEDS),default=tuple(SEEDS))
    args=p.parse_args()
    setup(1)
    worlds={s:decks(s) for s in args.splits}
    reference=language()
    for j in args.seeds:
        for f in args.forms:
            for m in args.modes:
                run(args.root,worlds,reference,f,j,m,args.wait)
