"""ALMANAC. Precompute only the frozen optical and language portion of the tick."""
from collections import defaultdict
from hashlib import sha256
import io
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from almanac_cell import sense,attend,expand,electrodes
from almanac_world import Pad
from almanac_cases import VERBS,TASKS,sign
from caravan_train import codes
from caravan_run import carry


def array(t):
    return sha256(t.contiguous().numpy().tobytes()).hexdigest()


def alphabet(actor):
    ids=[actor.port.encode(codes(" "+word)) for word in VERBS]
    assert all(len(row)==1 for row in ids)
    pieces=[int(t[0]) for t in ids]
    assert len(set(pieces))==len(VERBS)
    return pieces


def labels(pieces,data):
    # Correct pieces, silence beyond the final contact and play permissions.
    out=[]
    for d in data:
        for ans,go in zip(d["answers"],d["permits"],strict=True):
            out.append([go,len(ans),*[pieces[k] for k in ans],*[-1]*(4-len(ans))])
    return torch.tensor(out)


def collect(actor,atlas,data):
    accounts=[]
    tasks=[]
    reads=[]
    raw=sha256()
    for d in data:
        w=Pad(atlas,d["face"],d["scene"])
        history=[]
        for j,text in enumerate((d["account"],*d["questions"])):
            frame=w.show(text)
            raw.update(frame[14:44,64:691].tobytes())
            ids,cells=sense(actor,frame,j==0)
            history.append(int(np.array_equal(codes(text),cells)))
            # Missing cue gets a silent owner turn, never a replacement word.
            ids=ids or ([0,1,3] if j==0 else [1,3,2])
            (tasks if j else accounts).append(torch.tensor(ids,dtype=torch.long))
        reads.append(history)
    return accounts,tasks,reads,raw.hexdigest()


def restored(state):
    f=io.BytesIO()
    torch.save(state,f)
    f.seek(0)
    new=torch.load(f,weights_only=True,map_location="cpu")
    assert carry(new,None)==carry(state,None)
    return new


@torch.no_grad()
def observe(actor,atlas,data,repeat=False):
    a,q,reads,pixels=collect(actor,atlas,data)
    m=len(TASKS)
    assert len(q)==m*len(a)
    # Group by length to keep the true end of every clause in the state.
    # End padding of a question produces no scored current.
    groups=defaultdict(list)
    for j,v in enumerate(a):
        groups[len(v)].append(j)
    first=pad_sequence(a,batch_first=True,padding_value=4)
    second=pad_sequence(q,batch_first=True,padding_value=4)
    start=None
    evidence=sha256()
    duplicate=0
    for _,indexes in sorted(groups.items()):
        for k in range(0,len(indexes),12):
            js=indexes[k:k+12]
            u=torch.stack([a[j] for j in js])
            v,history=attend(actor,u)
            if start is None:
                start=v.new_zeros((*first.shape,v.size(2)))
                after=v.new_zeros((*second.shape,v.size(2)))
            start[js,:u.size(1)]=v
            block=carry(history,None)
            evidence.update(block.encode())
            if repeat:
                other=restored(history)
            for b in range(0,m,2):
                qs=[j*m+z for j in js for z in range(b,b+2)]
                z,tail=attend(actor,second[qs],expand(history,2))
                after[qs]=z
                if repeat:
                    y,t=attend(actor,second[qs],expand(other,2))
                    assert torch.equal(z,y) and carry(tail,None)==carry(t,None)
                    duplicate+=len(qs)
            assert carry(history,None)==block
    meta=dict(course=sign(data),n=len(a),nq=len(q),tokens=[sum(map(len,t)) for t in (a,q)],
              images=pixels,history=evidence.hexdigest(),restored=duplicate,
              optical=sum(map(sum,reads)),start=array(start),after=array(after),reads=reads,
              checksum=[array(first),array(second)],rail=array(electrodes(actor)))
    return (start,first>=8,after,second>=8),meta


def join(batch,j):
    x,a,y,b=batch
    u=j//len(TASKS)
    return torch.cat([x[u],y[j]],1),torch.cat([a[u],b[j]],1)
