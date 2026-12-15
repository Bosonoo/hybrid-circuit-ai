"""O1R. Same model. Broader practice and a uniform cost for replacing the old output."""
from pathlib import Path
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from spatial_fit import objective,check,fit
from spatial_lesson import Studio
from spatial_model import load
from position_book import STUDY,singles
from varied_fit import Broader
from project import K,Spoken
from lessons import Q,WORK,load_json
from train import setup
from assemble import digest

STEPS = 12000
RATE = .0018
SAMPLES = 768


class Workshop(Studio):
    def __init__(self,d,c,device):
        super().__init__(d,c,device,STUDY)
        one = np.array([[c.ids(x) for x in row] for row in singles()])
        self.t = (np.concatenate((self.t[0],one)),*self.t[1:])
        old = Broader(d,c,device)
        # Resample three fixed sets of old messages. Discard targets,
        # modes, paths, hidden variables and every earlier model output.
        bank = []
        for j in range(72):
            s = j%3+1
            n = 170000+j
            a = old.mix.records(s,n)[0]
            b = old.chat(n,s)[0]
            z = old.chains.sample(n,s)[0]
            bank.extend(row[:,:,:Q].reshape(-1,Q) for row in (a,b,z))
        self.old = np.concatenate(bank).astype(np.int32)
        assert (self.old>=0).all()
        self.table = torch.tensor(c.points(),device=device)

    def rows(self,j,seed):
        # Use new random seeds in the original deferred practice regime.
        return super().rows(j+41449,seed)

    def batch(self,j,seed,h):
        usual = super().batch(j,seed,h)
        rng = np.random.default_rng([235891,seed,j])
        messages = self.old[rng.integers(len(self.old),size=SAMPLES)]
        h.update(messages.tobytes())
        return usual+(self.table[torch.as_tensor(messages,device=self.device).long()],)


def resume(name,c,source,device):
    net,meta = load(name,c,device,source)
    assert digest(net.state_dict())==meta["model_hash"]
    net.requires_grad_(False)
    net.layout.requires_grad_(True)
    with torch.no_grad():
        # A single warm restart of the 3K address logits. Same on all
        # models. The sign, the order and the page values are preserved.
        z = net.layout.drive
        z.weight[3:3+3*K].mul_(.28)
        z.bias[3:3+3*K].mul_(.28)
    return net.train(),meta


def lesson(net,data):
    def price(choice):
        more = net.currents(data[-1]).gate[:,:1]
        # One and the same smooth, unsaturating cost on every message.
        # There is no flag indicating whether the old output is right.
        signals = torch.cat((choice,more),0)
        return .085*F.softplus(1.5*signals+3.).mean()
    return objective(net,data[:-1],penalty=price)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--source",default="O1")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = Workshop(d,c,a.device)
    print("Practice lines without targets",len(ds.old),flush=True)
    if a.names==["check"]:
        check(c,ds,a.device,a.source,builder=resume,task=lesson)
    else:
        for name in a.names:
            assert name in [arm+i for arm in "CG" for i in "123"]
            fit(name,c,ds,a.device,a.source,"O1R",STEPS,resume,lesson,RATE)
