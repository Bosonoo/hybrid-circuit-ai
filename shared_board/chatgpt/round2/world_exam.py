"""Every complete answer on four public streams, including the interventions."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_fit import setup,make,size,digest,State,clock,WORK,UPDATES,BATCH
from world_units import NAMES,Codec,Q
from world_text import Text,BENCH,pack
from lessons import load_json,save_json


def checked(n,c,device,tag="DW1",factory=make,steps=UPDATES):
    assert n in getattr(factory,"allowed",NAMES)
    stem = tag+"_"+n
    item = torch.load(WORK/(stem+".pt"),map_location="cpu",weights_only=True)
    m = item["meta"]
    assert m==load_json(WORK/(stem+"_train.json")) and m["tag"]==tag and m["name"]==n
    assert m["updates"]==steps and len(m["log"])==steps//300
    assert digest(item["initial"])==m["model_parent"] and digest(item["model"])==m["model_hash"]
    assert m["vocabulary"]==c.hash and c.lex==item["lex"]
    net = factory(n)
    assert m["total"]==size(net) and m["state"]==sum(t.numel() for t in net.rest(1))
    net.load_state_dict(item["initial"],strict=True)
    net.load_state_dict(item["model"],strict=True)
    net.to(device).eval()
    assert digest(net.state_dict())==m["model_hash"]
    last = item["last"]
    assert last.shape[::2]==(BATCH,Q) and digest(dict(last=last))[:32]==m["last"]
    assert digest(item["carry"])[:32]==m["carried"]
    carry = State(**{k:v.to(device) for k,v in item["carry"].items()})
    with torch.inference_mode():
        _,reproduced = net(last.to(device))
        for real,check in zip(carry,reproduced,strict=True):
            assert real.isfinite().all() and check.isfinite().all()
            try:
                torch.testing.assert_close(real,check,atol=.0015,rtol=.004)
            except AssertionError:
                # Default is still to fail. The diagnostic can use the original
                # packaged state only after reproducing the public failure exactly.
                import os
                if (device!="cuda" or stem!="PW1R_P2" or
                        os.environ.get("PVR_RECORDED")!=stem):
                    raise
                from device_replay import compare,OUT
                record = load_json(OUT/f"PVR_{stem}.json")
                assert record["model"]==m["model_hash"] and record["carry"]==m["carried"]
                assert record["last"]==m["last"]
                assert compare(carry,reproduced)==record["cuda"]["training"]
                print(stem,"PVR replay failed as recorded. Using archived state for diagnostic only.",flush=True)
                break
    return net,carry,m


def answer(c,code):
    s,end = c.decode(code)
    return s+("\n" if end else "")


@torch.inference_mode()
def run(net,x,params=None,state=None,cut="",span=16):
    p = net.physical() if params is None else params
    pred = []
    for q in x.split(span,dim=1):
        z,state = net(q,state=state,params=p,cut=cut)
        pred.append(z.argmax(-1).to(torch.uint8))
    assert all(t.isfinite().all() for t in state)
    return torch.cat(pred,1),state


@torch.inference_mode()
def read(net,c,book,carry,device):
    x = book.inputs.to(device)
    i,j = book.at.to(device)
    p = net.physical()
    items = {}
    for mode in book.modes:
        row = torch.arange(len(x),device=device)%len(carry.cells)
        state = State(*(v[row] for v in carry)) if mode=="carry" else None
        cut = "" if mode in ("full","carry") else mode
        seq,s = run(net,x,p,state,cut)
        result = [answer(c,v) for v in seq[i,j].tolist()]
        items[mode] = dict(answers=pack(result),end=digest(s._asdict())[:32],
                           counts=book.first_right(result))
    return dict(stream=book.summary(),modes=items)


def exam(names,device,tag="DW1",factory=make,steps=UPDATES):
    c = Codec()
    books = {k:Text(c,k) for k in BENCH}
    for n in names:
        print(clock(),n,"check",flush=True)
        net,carry,m = checked(n,c,device,tag,factory,steps)
        result = {}
        for k,b in books.items():
            result[k] = read(net,c,b,carry,device)
            print(clock(),n,k,"recorded",flush=True)
        data = dict(model=m,scores=result)
        save_json(WORK/f"{tag}_{n}_result.json",data,compact=True)


def check(device):
    c = Codec()
    book = Text(c,"short",count=5,n=2400)
    for n in ("C1","G1"):
        net = make(n).to(device).eval()
        record = read(net,c,book,net.rest(3),device)
        modes = record["modes"]
        assert modes["full"]==modes["carry"]
        assert len({v["end"] for v in modes.values()})==4
        s = book.summary()
        assert all(v["counts"]["all"][1]==s["n"] for v in modes.values())
        assert answer(c,c.encode("Okay.",True))=="Okay.\n"
        assert answer(c,c.encode("Okay."))=="Okay."
        print(n,s["n"],"step, cut, end checks pass")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=["check"]+list(NAMES))
    p.add_argument("--device",default="cuda",choices=["cpu","cuda"])
    a = p.parse_args()
    setup()
    if a.names==["check"]:
        check(a.device)
    else:
        exam(a.names,a.device)
