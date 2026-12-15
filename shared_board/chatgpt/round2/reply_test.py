"""R1. One stochastic conversation. Each pair differs on the first draw only."""
from pathlib import Path
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from scenes import Scene
from paper import step
from train import clock,setup
from project import Spoken
from lessons import load_json,save_json,WORK,ans
from reply_book import USER,OWN,OK
from reply_model import Replies,restore,TEMPERATURE,LIMIT
from reply_panels import N,SALT,KIND,scenarios

QUIET = 20
DURATION = 150
PACK = 192
assert N%PACK==0


def swap(pair):
    return tuple(a.roll(len(a)//2,0) for a in pair)


def interrupt(pair):
    return torch.zeros_like(pair[0]),pair[1]


def identical(a):
    return torch.equal(*a.chunk(2,0))


def targets(path,v):
    xy = path[:,-10:,:2]
    distance = np.linalg.norm(xy[:,:,None,:]-v.xy[:,None,:,:],axis=-1).max(1)
    assert np.isfinite(distance).all()
    assert ((distance<=1.5).sum(1)<=1).all()
    def reach(r):
        return np.where((distance<=r).any(1),distance.argmin(1),3)
    return reach(1.5),reach(1.)


def encode(values):
    return "".join(str(int(x)) for x in values)


def evaluate_history(agent,rows,view,draws,op,dog):
    # Batch contains both halves. The future inputs are identical for
    # the pair, regardless of the output. The model sees no pair ID.
    n = len(rows)
    dev = agent.device
    x = rows+rows
    v = Scene(*(np.concatenate([z,z]) for z in view))
    st = agent.net.start(2*n)
    hand = torch.as_tensor(v.start,device=dev)
    frame = v.raster(np.ones((2*n,3),bool),dev)
    columns = list(zip(*(r["user"] for r in x)))
    noise = np.concatenate([draws[:1],draws[2:]],0)
    noise = torch.as_tensor(np.concatenate([noise,draws[1:]],1),device=dev)
    assert noise.shape==(len(columns),2*n,LIMIT)
    assert torch.equal(*noise[1:].chunk(2,1))
    assert torch.all(noise[0,:n]!=noise[0,n:])
    intervention = dict(untouched=None,swap=swap,interrupt=interrupt)[op]
    same = dict(before=True,after=True,replies=True,paths=True)
    silent = torch.zeros((2*n,2),device=dev,dtype=torch.bool)
    spoken,done = [],[]
    for j,col in enumerate(columns):
        last = j==len(columns)-1
        t,eye = agent.observe(col,st,frame if last else None)
        if j==0:
            same["before"] = all(identical(a) for a in t.state)
        y,m,st = agent.respond(t,noise[j],operation=intervention if j==0 else None)
        end = m["finished"]
        if j==0:
            same["after"] = all(identical(a) for a in st)
        else:
            same["replies"] &= (y[:n]==y[n:] and end[:n]==end[n:])
        spoken.append(y)
        done.append(end)
        trace = []
        for _ in range(DURATION if last else QUIET):
            mv,velocity,down,st = agent.net.event(st,hand,eye,agent.motor_fixed,agent.visual)
            hand = step(hand,mv,velocity)
            trace.append(torch.cat((hand,(mv>0)[:,None],(down>0)[:,None]),1))
        path = torch.stack(trace,1)
        same["paths"] &= identical(path)
        if not last:
            silent |= path[:,:,2:].bool().any(1)
    # No grading, including spelling classification, before the episode is over.
    path = path.cpu().numpy()
    silent = silent.cpu().numpy()
    held,fine = targets(path,v)
    sentences = np.array(spoken).T
    ended = np.asarray(done,bool).T
    def colour(ix,options):
        reply = np.full(2*n,3)
        for j,s in enumerate(options):
            reply[(sentences[all_rows,ix]==s)&ended[all_rows,ix]] = j
        return reply
    all_rows = np.arange(2*n)
    at = np.array([r["self_first"] for r in x])
    first = colour(0,OWN)
    mine = colour(np.where(at,-3,-2),OWN)
    theirs = colour(np.where(at,-2,-3),USER)
    name = np.array([dog.format(v=r["dog"]) for r in x])
    remember = (sentences[:,-4]==name)&ended[:,-4]
    fill = np.array([r["filler"] for r in x],dtype=str)
    extra = ((sentences[:,4:-4]==fill)&ended[:,4:-4]).sum(-1)
    assert ((extra>=0)&(extra<=24)).all()
    basic = (sentences[:,[1,2,3,-1]]==OK)&ended[:,[1,2,3,-1]]
    data = dict(first=first,self_answer=mine,other_answer=theirs,dog=remember,held=held,fine=fine,
                motion=silent[:,0],ink=silent[:,1],press=(path[:,:,3]>0).any(1),
                ack=basic.all(1),finished=ended.all(1))
    out = {k:encode(a) for k,a in data.items()}
    out["filler"] = extra.tolist()
    samples = [dict(user=x[i]["user"],utterance=sentences[i].tolist(),ended=ended[i].tolist(),
                    goal=v.xy[i].tolist(),path=path[i].astype(float).round(5).tolist()) for i in (0,n)]
    return out,same,samples


def merge(parts):
    out = {}
    for k in parts[0][0]:
        blocks = [x[0][k] for x in parts]
        a = [v[:PACK] for v in blocks]+[v[PACK:] for v in blocks]
        out[k] = sum(a,[]) if k=="filler" else "".join(a)
        assert len(out[k])==2*N
    out["equal"] = {k:all(x[1][k] for x in parts) for k in parts[0][1]}
    return out


@torch.inference_mode()
def evaluate(name,d,device,prefix,*,loader=restore,session=Replies,make=scenarios,
             salt=SALT,save_as=None,include_long=False):
    c = Spoken(d)
    net,meta = loader(name,c,device,prefix)
    agent = session(net,c)
    prefix = save_as or prefix
    result = dict(name=name,meta=meta,salt=salt,temperature=TEMPERATURE,limit=LIMIT,pack=PACK,
                  quiet=QUIET,ticks=DURATION,started=clock())
    examples = {}
    for kind in KIND:
        stories,view,noise,h = make(int(name[1]),kind)
        row = dict(inputs=h)
        stories_ok = {}
        for op in (("untouched","swap","interrupt") if kind=="D" or (include_long and kind=="L") else ("untouched",)):
            parts = []
            for j in range(0,N,PACK):
                sl = slice(j,j+PACK)
                sub = Scene(*(v[sl] for v in view))
                parts.append(evaluate_history(agent,stories[sl],sub,noise[:,sl],op,ans(d,0)))
            row[op] = merge(parts)
            stories_ok[op] = parts[0][-1]
            print(clock(),prefix,name,kind,op,"complete")
        examples[kind] = stories_ok
        result[kind] = row
    result["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_reply_examples.json",examples,compact=True)
    save_json(WORK/f"{prefix}_{name}_reply_result.json",result,compact=True)


def checks():
    _,s,_,_ = scenarios(1,"D")
    path = np.zeros((N,DURATION,4))
    path[:,:,:2] = s.xy[:,0:1]
    path[0,-1,0] -= 1.01
    path[1,-10,1] -= 1.501
    path[2,-11,1] += 2.
    a,b = targets(path,s)
    assert list(a[:3])==[0,3,0] and list(b[:3])==[3,3,0]
    vec = torch.arange(8).float().reshape(4,2)
    assert torch.equal(swap(swap([vec]))[0],vec)
    for k in KIND:
        rows,v,draw,_ = scenarios(3,k)
        assert draw.shape[0]==len(rows[0]["user"])+1
    tag = [1,2,3]
    u = dict(letters="01"*PACK,filler=tag*(2*PACK//3))
    test = merge([(u,dict(before=True),None)]*(N//PACK))
    assert test==dict(letters="01"*N,filler=tag*(2*N//3),equal=dict(before=True))
    print("Endpoint, schedule and operation checks OK")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",default="R1")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.use_deterministic_algorithms(True)
    d = load_json(WORK/"practice.json")
    if a.names==["check"]:
        checks()
    else:
        for name in a.names:
            evaluate(name,d,a.device,a.prefix)
