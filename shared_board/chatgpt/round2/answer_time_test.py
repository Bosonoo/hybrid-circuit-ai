"""CP1R. Record every colour or silence since the first event, never select a time."""
from pathlib import Path
import sys
import argparse
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from answer_time_fit import NAMES,STEPS,TAG,make,sequence,clock,save_json,WORK
from chain_time_test import data,metadata,reconstruct,STEPS_AFTER
from cascade_test import endpoint,symbols

SALTS = {"A":381283,"B":381284}
BANKS = [(k,d,o) for k in SALTS for d in (range(1,5) if k=="A" else (4,)) for o in ("f","r")]


def examples(seed,k,d,o):
    return data(seed,k,d,o,salt=SALTS[k])


@torch.inference_mode()
def collect(net,bank,device,check=False):
    p = net.physical()
    first = next(iter(bank.values()))
    t = first.start
    assert all(v.start==t and len(v.x)==t+1+STEPS_AFTER for v in bank.values())
    assert all(np.array_equal(first.x[:t],v.x[:t]) for v in bank.values())
    records = {label:[] for label in [*bank,"off"]}
    batch = 384
    for j in range(0,batch if check else len(first.y),batch):
        ix = slice(j,j+batch)
        x = torch.from_numpy(first.x[:t,ix]).to(device)
        state = net.zero(x[0])
        head = []
        for e in net.drive(x):
            state = net.step(state,e,p)
            head.append(net.read(state,p))
        original = tuple(a.clone() for a in state if a is not None)
        for label in records:
            source = bank.get(label,first)
            tail = torch.from_numpy(source.x[t:,ix]).to(device)
            if label=="off":
                tail = torch.zeros_like(tail)
            values = list(head)
            s = state
            for e in net.drive(tail):
                s = net.step(s,e,p)
                values.append(net.read(s,p))
            z = torch.stack(values)
            assert torch.isfinite(z).all()
            if check:
                # Includes the entire statement prefix. The control uses a fused GRU in practice.
                torch.testing.assert_close(z,sequence(net,torch.cat((x,tail))),atol=.0002,rtol=.0006)
            assert all(torch.equal(v,state[i]) for i,v in enumerate(original))
            records[label].append(z.argmax(-1))
    rows = {k:[symbols(a) for a in torch.cat(v,1).cpu()] for k,v in records.items()}
    return {k:dict(**metadata(bank[k]),answers=rows[k],off=rows["off"]) for k in bank}


def check_all(device):
    for seed in (1,2,3):
        for k,d,o in BANKS:
            for label,t in examples(seed,k,d,o).items():
                reconstruct(t,d,int(label[1]))
                assert metadata(t)["inputs"]!=metadata(data(seed,k,d,o)[label])["inputs"]
    for a in "CFGP":
        net = make(a,1).eval().to(device)
        for k,d,o in (("A",1,"f"),("A",3,"r"),("B",4,"r")):
            for record in collect(net,examples(1,k,d,o),device,True).values():
                assert len(record["off"])==len(record["answers"])==4*d+21
                assert record["off"][:4*d]==record["answers"][:4*d]
                assert all(len(v)==384 for v in record["answers"]+record["off"])
        print(a,device,"all pulses, prefixes, silence partners and steps checked")


def run(name,device):
    net,m = endpoint(name,device,TAG,make,STEPS)
    panels = {}
    for config in BANKS:
        panels.update(collect(net,examples(int(name[1]),*config),device))
    assert len(panels)==16
    save_json(WORK/f"{TAG}_{name}_result.json",dict(meta=m,panels=panels),compact=True)
    print(clock(),TAG,name,"recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+",choices=("check",*NAMES))
    ap.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if args.names==["check"]:
        check_all(args.device)
    else:
        for name in args.names:
            run(name,args.device)
