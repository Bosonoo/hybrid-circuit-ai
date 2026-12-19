"""Change gradient reach, with identical forward scheduling in both arms.

Each update visits four of the 16 normal streams. A 4-update cycle covers
every stream equally. The remaining streams retain all their voltages and
their own next position. The grouped state is a batch of independent lives.
"""
import torch
from book_cell import detached


LANES=((0,5,11,1),(2,6,12,7),(3,8,13,9),(4,10,14,15))
LENGTH=2048
BLOCK=256


def validate(args,data):
    if not (args.kind=="cadenza" and args.ballad and args.answers and args.brief
            and tuple(data.shares)==(5,6,5) and args.copies==1
            and args.length==LENGTH and args.cord in ("short","through")):
        raise ValueError("CORD requires the registered CADENZA schedule")


def groups(device):
    return torch.tensor(LANES,dtype=torch.long,device=device)


def schedule(data,rows,j,width=LENGTH):
    packet,early=data.brief_batch(j//len(LANES),width)
    lane=rows[j%len(LANES)]
    return packet.index_select(0,lane),early.index_select(0,lane),lane


def gather(state,lane):
    return tuple(tuple(z.index_select(0,lane) for z in layer) for layer in state)


@torch.no_grad()
def finish(state,tail,lane):
    return tuple(tuple(a.index_copy(0,lane,b) for a,b in zip(layer,new,strict=True))
                 for layer,new in zip(state,tail,strict=True))


def train(net,symbols,state,lane,horizon,block=BLOCK):
    if horizon not in ("short","through") or symbols.size(1)%block:
        raise ValueError("truncation")
    out=[]
    part=gather(state,lane)
    for k,x in enumerate(symbols.split(block,1)):
        if k and horizon=="short":
            part=detached(part)
        y,part=net(x,part)
        out.append(y)
    return torch.cat(out,dim=1),finish(state,part,lane)
