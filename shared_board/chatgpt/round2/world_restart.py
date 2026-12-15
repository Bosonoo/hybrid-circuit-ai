"""DW1. Stop the first Python process completely. Restore without the earlier text."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_exam import answer,checked,setup,make,digest,State,WORK,UPDATES,Codec,NAMES,save_json
from world_units import source_id,Q
from world_text import restart_cases,pack


def archive(tag,n):
    path = WORK/"preview"/tag
    path.mkdir(parents=True,exist_ok=True)
    return path/(n+".pt")


def save_live(path,n,net,c,state):
    # Only the inference snapshot is needed after a cold start.
    obj = dict(name=n,lex=c.lex,model=net.state_dict(),state=state._asdict())
    torch.save(obj,path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)


def load_live(path,factory=make):
    item = torch.load(path,map_location="cpu",weights_only=True)
    assert set(item)=={"name","lex","model","state"}
    c = Codec(item["lex"])
    net = factory(item["name"]).cpu().eval()
    net.load_state_dict(item["model"],strict=True)
    s = State(**item["state"])
    assert all(v.shape==w.shape and v.isfinite().all() for v,w in zip(s,net.rest(len(s.cells)),strict=True))
    return item["name"],net,c,s


def padded(c,rows):
    a = torch.zeros(len(rows),max(map(len,rows)),Q,dtype=torch.long)
    for i,r in enumerate(rows):
        a[i,:len(r)] = torch.tensor([c.question(q) for q in r])
    return a


@torch.inference_mode()
def speak(net,c,x,s=None):
    # In both processes take only a single new line at a time.
    y = [[] for _ in range(len(x))]
    p = net.physical()
    for q in x.split(1,1):
        z,s = net(q,s,p)
        a = z[:,0].argmax(-1).tolist()
        for i in torch.where(q[:,0,0]!=0)[0].tolist():
            y[i].append(answer(c,a[i]))
    return [t for r in y for t in r],s


def state_hash(s):
    return digest(s._asdict())[:32]


def evening(names,tag="DW1",factory=make,steps=UPDATES):
    c = Codec()
    r = restart_cases(c)
    # The second process can read only the new prompts and live snapshot.
    tail = [row[1] for row in r]
    save_json(WORK/f"{tag}_after.json",tail)
    first = padded(c,[row[0] for row in r])
    second = padded(c,tail)
    for n in names:
        net,_,m = checked(n,c,"cpu",tag,factory,steps)
        one,s = speak(net,c,first)
        two,end = speak(net,c,second,s)
        before = state_hash(s)
        # A full-length unbroken run, without column padding in between.
        whole = padded(c,[a+b for a,b,_ in r])
        same,v = speak(net,c,whole)
        serial = []
        i,j = 0,0
        for a,b,_ in r:
            serial.extend(one[i:i+len(a)])
            serial.extend(two[j:j+len(b)])
            i,j = i+len(a),j+len(b)
        assert serial==same and state_hash(v)==state_hash(end)
        # Check that an evening without the later prompts yields the same state.
        old,state = speak(net,c,first)
        assert old==one and state_hash(state)==before
        save_json(WORK/f"{tag}_{n}_evening.json",dict(before=before,end=state_hash(end),
                  model=m["model_hash"],inputs=source_id(repr(r).encode()),
                  first=pack(one),second=pack(two),whole=pack(same)),compact=True)
        save_live(archive(tag,n),n,net,c,state)
        print(n,"saved and independent uninterrupted run recorded",flush=True)


def morning(names,tag="DW1",factory=make):
    from lessons import load_json
    later = load_json(WORK/f"{tag}_after.json")
    for n in names:
        name,net,c,s = load_live(archive(tag,n),factory)
        assert n==name
        before = state_hash(s)
        y,end = speak(net,c,padded(c,later),s)
        save_json(WORK/f"{tag}_{n}_morning.json",dict(before=before,end=state_hash(end),
                  model=digest(net.state_dict()),inputs=source_id(repr(later).encode()),
                  second=pack(y)),compact=True)
        print(n,"restored answers recorded",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=["evening","morning"])
    p.add_argument("names",nargs="+",choices=NAMES)
    a = p.parse_args()
    setup()
    (evening if a.phase=="evening" else morning)(a.names)
