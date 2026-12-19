"""Trainable one-current presence check, inside pointing only."""
from hashlib import sha256
import json
import numpy as np
from hold_cell import HoldPage


def light(rgb):
    seen=rgb[224:304,:,1].astype(np.float32).reshape(10,8,100,8).mean((1,3))
    return ((seen-seen.mean())/32.).ravel()


def potential(coeff,rgb):
    return float(light(rgb)@coeff[:-1]+coeff[-1])


class Revised(HoldPage):
    def __init__(self,root,kind,seed):
        super().__init__(root,kind,seed)
        d=root/("v2lastlens"+str(seed))
        rec=json.loads((d/"fit.json").read_bytes())
        proof=sha256((d/"read.npy").read_bytes()).hexdigest()
        assert proof==rec["weights"] and seed==rec["seed"]
        self.coef=np.load(d/"read.npy",allow_pickle=False)
        assert self.coef.shape==(1001,) and np.isfinite(self.coef).all()
        self.proof=dict(**{k:v for k,v in self.proof.items() if k!="weights"},
                        prior=self.proof["weights"],current=proof,extra=len(self.coef),
                        weights=sha256((self.proof["weights"]+proof).encode()).hexdigest())

    def tick(self,rgb,prev):
        raw,nxt=super().tick(rgb,prev)
        if nxt.channel.any() and nxt.channel.argmax()==0 and potential(self.coef,rgb)<0:
            return np.zeros(3,np.float32),nxt
        return raw,nxt
