"""Loss-only SPINE exercise. The forward rule remains GLINT.

The fixed projection scores the read voltage against contact patterns.
It has no weights. Ignored in generation and held next-contact loss.
"""
import json
import numpy as np
import torch
from torch.nn import functional as F
from book_stream import digest,CODE,ANSWER,token_cost


EDITION="40f93e1ae81355b20743ce140de816262b1cd1a7e5b97f71683c51dbb6b5061c"
MARK="408e30f8c078fd3aabb8ace7c8dfe88065e04e0c6cb0fe7726b4be9debb19ea5"
DELAY=8


class Labels:
    def __init__(self,args,data,src=None):
        if (not args.lantern or args.kind!="glint" or args.length!=256 or args.copies!=1
                or args.parts!="3,3,3" or data.mark!=EDITION):
            raise ValueError("requires matching GLINT practice material")
        src=args.data/"marks.bin" if src is None else src
        if digest(src)!=MARK:
            raise ValueError("marks changed")
        raw=np.fromfile(src,dtype=np.uint8)
        self.rows=[]
        cursor=0
        for (blob,offsets),key in zip(data.series,("salon","fables","situations"),strict=True):
            chunks=[]
            for n in range(3):
                meta=json.loads((args.data/(key+"_"+format(n,"03d")+".json")).read_bytes())
                length=meta["tokens"]
                end=cursor+(length+7)//8
                chunk=np.unpackbits(raw[cursor:end],bitorder="little")
                if chunk.size<length or chunk[length:].any():
                    raise ValueError("malformed packet")
                chunks.append(chunk[:length])
                cursor=end
            bits=torch.tensor(np.concatenate(chunks),device=blob.device,dtype=torch.bool)
            if bits.shape!=blob.shape or (bits&(((blob&ANSWER)==0)|((blob&CODE)<8))).any():
                raise ValueError("target marks must select only an answer")
            self.rows.append((bits,offsets))
        if cursor!=len(raw):
            raise ValueError("unexpected payload")

    def batch(self,index,length):
        t=torch.arange(1,length+1,device=self.rows[0][0].device)[None]+index*length
        return torch.cat([bits[(starts+t)%bits.numel()] for bits,starts in self.rows])


def active(packed,marks):
    # At a marked answer position, the interval to its earlier prediction
    # consists entirely of the same answer. Never span the truncation cut.
    replying=((packed&ANSWER)!=0)&((packed&CODE)>=8)
    allowed=replying.unfold(1,DELAY+1,1).all(-1)
    return marks[:,DELAY:]&allowed


def electrical(light,grid,related,targets):
    z=F.linear(light.float(),grid.float())*(12./grid.size(-1))
    logp=z.log_softmax(-1)
    alt=related[targets]
    a=logp.gather(-1,targets.unsqueeze(-1)).squeeze(-1)
    b=logp.gather(-1,alt.unsqueeze(-1)).squeeze(-1)
    # A matching spelling with or without a leading space shares credit.
    return -torch.where(targets==alt,a,torch.logaddexp(a,b))


def mean_selected(x,mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


def extra(mode,net,logits,light,targets,marks):
    if mode not in ("fleck","spine"):
        raise ValueError("loss timing")
    repeated=mean_selected(token_cost(logits,targets),marks)
    score=light[:,:-DELAY] if mode=="spine" else light[:,DELAY:]
    asked=(targets[:,DELAY:]&CODE).long()
    alignment=electrical(score,net.grid,net.related,asked)
    return .12*repeated+.06*mean_selected(alignment,active(targets,marks))
