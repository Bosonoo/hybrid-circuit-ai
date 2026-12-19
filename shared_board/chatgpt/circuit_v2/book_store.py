"""Data-only transport for a training snapshot of the lexical circuit.

The training host may export its own checkpoint. The receive side accepts
only primitive JSON and bounded numeric arrays, never the writer's pickle.
Use the matching trainer to resume from the locally materialised checkpoint.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
import sys

MAGIC=b"V2ROWS01"
LIMIT=950_000_000
HEADER=1_000_000
REQUIRED=set("model opt hash step best unimproved live cpu_rng gpu_rng".split())
SIZES={"float32":4,"int64":8,"uint8":1,"bfloat16":2,"float64":8,"int32":4,"bool":1}


def require(cond):
    if not cond:
        raise ValueError("snapshot rejected")


def signature(path):
    h=sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def validate(s):
    require(type(s) is dict and set(s)==REQUIRED and type(s["step"]) is int and 0<s["step"]<10**6)
    require(re.fullmatch(r"[0-9a-f]{64}",s["hash"]) and type(s["unimproved"]) is int)
    require(isinstance(s["model"],dict) and isinstance(s["opt"],dict) and
            set(s["opt"])=={"state","param_groups"} and isinstance(s["live"],tuple))


def pack(target,snapshot,original):
    import torch
    validate(snapshot)
    buffers=[]
    def node(x):
        if isinstance(x,torch.Tensor):
            y=x.detach().contiguous().cpu()
            dt=str(y.dtype).split(".")[-1]
            require(dt in SIZES and y.numel()>0)
            buffers.append(y.reshape(-1).view(torch.uint8).numpy())
            return ["t",dt,list(x.shape)]
        if isinstance(x,dict):
            return ["d",[[k,node(v)] for k,v in x.items()]]
        if isinstance(x,(tuple,list)):
            return ["l" if isinstance(x,list) else "p",[node(v) for v in x]]
        require(x is None or type(x) in (float,int,str,bool))
        return ["v",x]
    head=json.dumps([original,node(snapshot)],separators=(",",":"),allow_nan=False).encode()
    require(len(head)<HEADER and sum(b.size for b in buffers)+len(head)+12<LIMIT)
    with target.open("xb") as f:
        f.write(MAGIC+struct.pack("<I",len(head))+head)
        for b in buffers:
            b.tofile(f)
    return signature(target)


def unpack(path,digest,original,materialise=True):
    require(sys.byteorder=="little" and path.stat().st_size<LIMIT and path.is_file() and not path.is_symlink())
    require(signature(path)==digest)
    if materialise:
        import torch
    shapes=[]
    with path.open("rb") as f:
        require(f.read(8)==MAGIC)
        nb=struct.unpack("<I",f.read(4))[0]
        require(0<nb<HEADER)
        parent,metadata=json.loads(f.read(nb))
        require(parent==original and re.fullmatch("[a-f0-9]{64}",parent))
        def load(x,depth=0):
            require(type(x) is list and depth<24 and len(x) in (2,3))
            k=x[0]
            if k=="t":
                dt,dims=x[1:]
                require(dt in SIZES and type(dims) is list and len(dims)<=6 and
                        all(type(i) is int and 0<i<=80_000_000 for i in dims))
                n=SIZES[dt]*math.prod(dims)
                require(f.tell()+n<=path.stat().st_size and n<=320_000_000)
                shapes.append((f.tell(),n,dt,tuple(dims)))
                if not materialise:
                    f.seek(n,1)
                    return len(shapes)-1
                src=bytearray(n)
                require(f.readinto(src)==n)
                return torch.frombuffer(src,dtype=getattr(torch,dt)).reshape(dims)
            require(len(x)==2)
            v=x[1]
            if k=="v":
                require(v is None or type(v) in (int,bool,str) or type(v) is float and math.isfinite(v))
                return v
            require(type(v) is list)
            if k=="d":
                out={}
                for name,z in v:
                    require(type(name) in (str,int) and name not in out)
                    out[name]=load(z,depth+1)
                return out
            require(k in ("l","p"))
            value=[load(z,depth+1) for z in v]
            return tuple(value) if k=="p" else value
        result=load(metadata)
        require(not f.read(1))
        validate(result)
    return result,shapes


def inspect(path,digest,original):
    data,index=unpack(path,digest,original,False)
    h=sha256()
    with path.open("rb") as f:
        for name,i in data["model"].items():
            require(type(i) is int and 0<=i<len(index))
            if name.startswith("fields.") and name.endswith(".bias"):
                continue  # fixed time-constant buffer in LINK, outside the flat file
            p,n,dt,shape=index[i]
            require(dt=="float32")
            f.seek(p)
            while n:
                buf=f.read(min(1<<20,n))
                require(len(buf)>0)
                h.update(buf)
                n-=len(buf)
    return dict(sha256=digest,original=original,weights=h.hexdigest(),config=data["hash"],
                step=data["step"],arrays=len(index),size=path.stat().st_size)


def export(source,dest,original):
    import torch
    require(signature(source)==original and sys.byteorder=="little")
    state=torch.load(source,weights_only=True,map_location="cpu")
    digest=pack(dest,state,original)
    return inspect(dest,digest,original)


def restore(source,dest,digest,original):
    import torch
    state,_=unpack(source,digest,original)
    with dest.open("xb") as f:
        torch.save(state,f)
    return dict(config=state["hash"],step=state["step"],sha256=signature(dest))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("export","inspect","restore"))
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--original",required=True)
    parser.add_argument("--digest")
    parser.add_argument("--dest",type=Path)
    args=parser.parse_args()
    if args.action=="export":
        result=export(args.source,args.dest,args.original)
    elif args.action=="restore":
        result=restore(args.source,args.dest,args.digest,args.original)
    else:
        result=inspect(args.source,args.digest,args.original)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
