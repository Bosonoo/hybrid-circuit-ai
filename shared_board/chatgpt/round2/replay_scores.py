"""PVS. Preserve the original scores from the split path and measure the replay."""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import picture_compare as paths
import pulse_edits as edits
import pulse_names as pets
from pulse_local_exam import TAG,STEPS,NAMES,setup
from pulse_local import make
from world_exam import Codec,WORK,checked,save_json,load_json,digest,clock,answer

DPA = "DPA"
PWE = "PWE"
PWN = "PWN"
TASKS = (DPA,PWE,PWN)


class Observe:
    def __init__(self,c):
        self.c = c
        self.records = []

    def __call__(self,observed,reference):
        assert observed.shape==reference.shape
        assert observed.isfinite().all() and reference.isfinite().all()
        assert observed.dtype==reference.dtype
        precise = observed.dtype==torch.float64
        atol,rtol = (1.e-8,1.e-7) if precise else (.0005,.003)
        size = observed.shape[0]
        assert list(observed.shape[-2:])==[25,227]
        off = ~torch.isclose(observed,reference,atol=atol,rtol=rtol)
        try:
            torch.testing.assert_close(observed,reference,atol=atol,rtol=rtol)
        except AssertionError:
            assert off.any()
        else:
            assert not off.any()
        delta = (observed-reference).abs().reshape(size,-1)
        a,b = [x.argmax(-1).reshape(size,-1) for x in (observed,reference)]
        changed = []
        for i in torch.where((a!=b).any(1))[0].tolist():
            left,right = a[i].tolist(),b[i].tolist()
            changed.append(dict(row=i,observed=left,reference=right,
                                words=[answer(self.c,w) for w in (left,right)]))
        self.records.append(dict(precise=precise,width=delta.shape[1],
               peak=delta.max(1).values.tolist(),off=off.reshape(size,-1).sum(1).tolist(),
               changes=changed,digest=digest(dict(scores=observed,reference=reference))[:32]))


def keep(path,record):
    if path.exists():
        assert load_json(path)==record,path.name
    else:
        save_json(path,record,compact=True)


def run(task,names):
    device = "cuda"
    c = Codec()
    cache = {}
    for n in names:
        net,_,meta = checked(n,c,device,TAG,make,STEPS)
        seed = int(n[1])
        groups = {}
        def observe(key):
            o = Observe(c)
            groups[key] = o.records
            return o
        if task==DPA:
            if "all" not in cache:
                cache["all"] = paths.material(c)
            net.double()
            stamp = digest(net.state_dict())
            data = {k:paths.compute(net,c,item,device,observer=observe(k))
                    for k,item in cache["all"].items()}
            assert digest(net.state_dict())==stamp
            raw = dict(meta=meta,panels=data)
        elif task==PWE:
            if seed not in cache:
                cache[seed] = edits.material(c,seed)
            data = {k:edits.evaluate(net,c,item,device,observer=observe(k))
                    for k,item in cache[seed].items()}
            raw = dict(meta=meta,panels=data)
        else:
            assert task==PWN
            if seed not in cache:
                cache[seed] = {k:pets.cases(c,seed,k) for k in pets.ORDER}
            def visit(label):
                return {k:pets.test(net,c,item,device,observer=observe(label+k))
                        for k,item in cache[seed].items()}
            single = visit("single_")
            net.double()
            data = visit("double_")
            raw = dict(meta=meta,cases=data,single=single)
        stem = f"{task}_{TAG}_{n}"
        output = WORK/(stem+("_precise.json" if task==PWN else "_result.json"))
        if task==DPA and n in NAMES[:7]:
            assert output.is_file()
        keep(output,raw)
        keep(WORK/f"PVS_{task}_{n}.json",dict(name=n,task=task,model=meta["model_hash"],
                                             groups=groups))
        print(clock(),task,n,"comparisons saved",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task",choices=TASKS)
    p.add_argument("names",nargs="+",choices=NAMES)
    args = p.parse_args()
    setup()
    run(args.task,args.names)
