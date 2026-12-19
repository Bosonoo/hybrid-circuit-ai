"""Read-only, low-memory reference for one RC utterance at a time.

Reads local numerical parameters only. It cannot load Python objects,
select an application, issue an OS event or access additional context.
It is also an independent check of the training scan, without PyTorch.
"""
import argparse
import json
import math
from pathlib import Path
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from hashlib import sha256
import numpy as np
from tokenizers import Tokenizer


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def normal(x):
    return x/np.sqrt((x*x).mean(axis=-1,keepdims=True)+np.float32(1.e-5))


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x,-80.,80.)))


def silu(x):
    return x*sigmoid(x)


class Voltage:
    def __init__(self,array,d,depth):
        self.d=d
        self.depth=depth
        i=0
        def read(*shape):
            nonlocal i
            k=math.prod(shape)
            t=array[i:i+k].reshape(*shape)
            i+=k
            return t
        self.letters=read(4096,d)
        self.blocks=[(sigmoid(read(d)),read(d),read(3*d,d),read(d,d),read(4*d,d),read(d,2*d))
                     for _ in range(depth)]
        if i!=len(array) or not np.isfinite(array).all():
            raise ValueError("bad parameter dimensions")

    def initial(self,batch=1):
        return np.zeros((self.depth,2,batch,self.d),dtype=np.float32)

    def step(self,symbols,live):
        """Advance live in place. Always pass a fresh copy for counterfactuals."""
        tokens=np.asarray(symbols,dtype=np.int64).reshape(-1)
        if not np.all((tokens>=0)&(tokens<4096)) or live.shape!= (self.depth,2,len(tokens),self.d):
            raise ValueError("symbol or current dimensions")
        reset=tokens==0
        if reset.any():
            live[:,:,reset,:]=0
        x=self.letters[tokens]*np.float32(math.sqrt(self.d))
        for i,(lag,leak,drive,port,mix,back) in enumerate(self.blocks):
            v,old=live[i]
            u=normal(x)
            k,e,r=np.split((u+lag*(old-u))@drive.T,3,-1)
            a=sigmoid(k+leak)
            v[:]=a*v+(1-a)*np.tanh(e)
            old[:]=u
            x=x+(normal(v)*silu(r))@port.T
            h,p=np.split(normal(x)@mix.T,2,-1)
            x=x+(silu(h)*p)@back.T
        return normal(x)@self.letters.T


def load(home,run):
    program=home/"v2books/edition1/alphabet.json"
    m=json.loads(run.with_suffix(".json").read_text())
    c=m["plan"]["config"]
    wt=run.with_suffix(".f32")
    d,l={"small":(256,6),"medium":(448,8),"large":(640,12)}[c["size"]]
    if (c["kind"]!="rail" or digest(program)!=c["alphabet"] or wt.stat().st_size!=4*c["count"] or
        digest(wt)!=m["progress"][-1]["sha256"]):
        raise ValueError("incompatible alphabet or weights")
    return Tokenizer.from_file(str(program)),Voltage(np.memmap(wt,dtype="<f4",mode="r"),d,l)


def answer(codec,net,prev,text,limit=256):
    seq=([0] if prev is None else [])+[1]+[8+t for t in codec.encode(text).ids]+[3,2]
    if prev is None:
        prev=net.initial()
    for i in seq:
        logits=net.step([i],prev)
    result=[]
    for _ in range(limit):
        i=int(logits.argmax())
        if i==3:
            net.step([i],prev)
            return codec.decode(result),prev
        if i<8:
            break
        result.append(i-8)
        logits=net.step([i],prev)
    return codec.decode(result),None


def interactive():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--limit",type=int,default=512)
    args=parser.parse_args()
    home=Path(os.environ.get("CIRCUIT_V2_HOME",Path.home()/"Documents/data/hybrid-circuit-v2")).resolve()
    codec,net=load(home,args.run)
    live=None
    print("Experimental direct text. No device actions. Empty line exits.")
    while True:
        try:
            question=input("> ")
        except EOFError:
            break
        if not question:
            break
        reply,live=answer(codec,net,live,question,args.limit)
        print("".join(s for s in reply if s.isprintable() or s=="\n"))
        if live is None:
            print("Incomplete turn.")
            break


if __name__=="__main__":
    interactive()
