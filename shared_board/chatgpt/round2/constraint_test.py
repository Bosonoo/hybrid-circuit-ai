"""HZ. Measure the normal model first, then change stored contributions for diagnosis."""
from pathlib import Path
import sys
from unittest.mock import patch
import argparse
import os

if __name__=="__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

from constraints import SALT,B,N,DEPTHS,METHODS,panel,branch,signed,synthetic
from write_probe import monitor_receive
from alias_test import speak,load,Linked,score,QUIET,MOTION
from project import Spoken
from assemble import digest
from lessons import WORK,load_json,save_json
from train import setup,clock


def same(a,b):
    assert all(np.array_equal(x,y) for x,y in zip(a[:4],b[:4]))
    assert all(torch.equal(x,y) for x,y in zip(a[4:6],b[4:6]))
    for s,t in zip(a[6:],b[6:]):
        assert len(s)==len(t) and all(torch.equal(x,y) for x,y in zip(s,t))


def measure(agent,batch,h):
    texts,want,view,last,truth,fingerprint = batch
    n = len(texts)
    assert n==B
    net = agent.net
    dev = agent.device
    scene = view.raster(np.ones((n,3),bool),dev)
    lines = list(map(list,zip(*texts)))
    live = net.start(n)
    zero = live.links
    pos = torch.as_tensor(view.start,device=dev)
    quiet = torch.ones(n,2,dtype=torch.bool,device=dev)
    writes = []
    layer = net.relations
    assert net.budget==12 and "receive" not in vars(layer)
    def requests(start):
        t,at,reply,end,first = speak(agent,lines[-2],start,pos)
        final,at,ack,done,path = speak(agent,lines[-1],t,at,scene,MOTION)
        return reply,end,ack,done,first,path,t,final
    acknowledged = 0
    with patch.object(layer,"receive",monitor_receive(layer,writes)):
        for messages in lines[:-2]:
            live,pos,sound,ok,path = speak(agent,messages,live,pos)
            quiet &= ~path[:,:,2:].bool().any(1)
            acknowledged += int(((sound=="Okay.")&ok).sum())
    assert len(writes)==3*h
    entry = dict(inputs=fingerprint,h=h,ack=acknowledged,ack_n=3*h*n,
                 early_move=int((~quiet[:,0]).sum()),early_ink=int((~quiet[:,1]).sum()))
    first = [dict(truth=truth[i],statements=texts[i*N],centres=view.xy[i*N].tolist(),responses={})
             for i in (0,1)]
    def record(mode,trial):
        reply,end,ack,complete,question,action = trial[:6]
        path = action.cpu().numpy()
        grade = score(reply,end,path[:,:,:2],path[:,:,2]>0,path[:,:,3]>0,view,want,None)
        out = quiet&~question[:,:,2:].bool().any(1)
        grade.update(ack=int(((ack=="Okay.")&complete).sum()),quiet=int(out.all(1).sum()),
                     q_move=int((question[:,:,2]>0).any(1).sum()),q_down=int((question[:,:,3]>0).any(1).sum()))
        entry[mode] = grade
        for i,row in zip((0,N),first):
            row["responses"][mode] = dict(answer=reply[i],end=bool(end[i]),ack=ack[i],
                finished=bool(complete[i]),final=path[i,-10:,:2].astype(float).round(4).tolist())
    ordinary = requests(live)
    record("full",ordinary)
    before = digest(dict(live._asdict(),hand_position=pos))[:32]
    with patch.object(net,"budget",1):
        one = requests(live)
        record("one",one)
        # Only after ordinary trials may an audit look at the endpoint labels.
        terminal = torch.zeros(n,len(writes),device=dev,dtype=torch.bool)
        terminal.scatter_(1,torch.as_tensor(last,device=dev),True)
        assert (terminal.sum(1)==3).all().item()
        alternates,entry["additivity"] = branch(zero,writes,terminal)
        assert all(torch.equal(x,y) for x,y in zip(alternates["one"],live.links))
        for mode,links in alternates.items():
            start = live._replace(metric=links.metric,coupling=links.coupling)
            if mode=="one":
                data = []
                with patch.object(layer,"receive",monitor_receive(layer,data)):
                    trial = requests(start)
                assert len(data)==2
                same(one,trial)
                entry["parity"] = True
                entry["question"] = signed(writes,data[0][0],links,last,h)
                entry["move"] = signed(writes+data[:1],data[1][0],trial[-2].links,last,h)
            else:
                record(mode,requests(start))
    assert net.budget==12 and "receive" not in vars(layer)
    assert digest(dict(live._asdict(),hand_position=pos))[:32]==before
    entry["history"] = before
    return entry,first


@torch.inference_mode()
def evaluate(name,d,c,device):
    net,meta = load(name,c,device,"H1R")
    agent = Linked(net,c)
    r = dict(started=clock(),name=name,model_hash=digest(net.state_dict()),meta=meta,
             salt=SALT,quiet=QUIET,motion=MOTION,methods=list(METHODS))
    first = {}
    for h in DEPTHS:
        cases = panel(d,c,int(name[1]),h)
        r[str(h)],first[str(h)] = measure(agent,cases,h)
        print(clock(),"HZ",name,h,"recorded",flush=True)
    assert r["model_hash"]==digest(net.state_dict())
    r["ended"] = clock()
    save_json(WORK/f"HZ_{name}_examples.json",first,compact=True)
    save_json(WORK/f"HZ_{name}_result.json",r,compact=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    if a.names==["check"]:
        synthetic(a.device)
        for i in (1,2,3):
            print(i,*[panel(d,c,i,h)[-1][:8] for h in DEPTHS])
    else:
        for name in a.names:
            evaluate(name,d,c,a.device)
