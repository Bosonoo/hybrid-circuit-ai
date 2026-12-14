"""E1. The intact V10 runner owns every pixel, motion limit and score."""
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,Codec,load_json,save_json
from retina import observer,Watch
from v10_world import referee,BLOBS
from train import setup,clock


class Agent:
    """Only frame and proprioception cross the V10 interface. No teacher calls."""
    def __init__(self,system,n):
        self.system = system
        self.state = system.net.start(n)
        self.sample = []
        self.first = hashlib.blake2b(digest_size=12)
        self.t = 0

    @torch.inference_mode()
    def __call__(self,frames,on,off,worlds):
        position = np.asarray([w.pos for w in worlds],dtype=np.float32)
        if self.t<48:
            self.first.update(frames.tobytes())
            self.first.update(position.tobytes())
        self.t += 1
        raw = torch.from_numpy(frames).to(self.system.device,non_blocking=True)
        pos = torch.from_numpy(position).to(self.system.device,non_blocking=True)
        move,v,pen,self.state = self.system.look(pos,self.state,raw)
        a = torch.cat((move[:,None],pen[:,None],v),1).cpu().numpy()
        if len(self.sample)<520:
            self.sample.append([*[round(float(z),3) for z in position[0]],int(a[0,1]>0)])
        return a[:,0]>0,a[:,2:].astype(np.float64),a[:,1]>0


@torch.inference_mode()
def evaluate(vd,name,c,device,prefix="E1",loader=observer,system=Watch,base_seed=7,probe_seed=41071):
    net,meta = loader(name,c,device,prefix)
    row = dict(name=name,started=clock(),meta=meta,blobs=BLOBS,original_seed=base_seed,probe_seed=probe_seed)
    for label,probe,n,t,seed in [("official",None,200,1500,base_seed),("fresh",None,48,900,probe_seed),
                                 ("blind","blind",48,900,probe_seed),("live","live",48,900,probe_seed)]:
        net.retina.probe = probe
        agent = Agent(system(net,c),n)
        print(clock(),name,label,"starting",flush=True)
        res = vd.run_bench(agent,B=n,T=t,seed=seed)
        assert agent.t==t
        res.update(streams=n,ticks=t,seed=seed,first=agent.first.hexdigest(),ended=clock())
        row[label] = res
        if label=="official":
            save_json(WORK/f"{prefix}_{name}_action_example.json",agent.sample,compact=True)
        save_json(WORK/f"{prefix}_{name}_result.json",row)
        print(clock(),name,label,"scored",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    vd = referee()
    c = Codec(load_json(WORK/"practice.json"))
    for name in args.names:
        evaluate(vd,name,c,args.device)
