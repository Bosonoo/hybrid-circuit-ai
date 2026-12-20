"""Frozen direct-port lessons. All identity and answer targets stay in the trainer."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import re
import sys
import argparse
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from wholeword_cell import (SITES,TURNS,STEPS,VALUE,FEATURE,signs,words,levels,contacts,
                            pack,Region,hear)
from wholeword_cases import freeze,SEED,MODELS,TRAIN
from rollcall_cases import alphabet,material,unpack
from book_train import store,signature,digest
from spindle_load import prepared
from galley_run import state_distance

SEAL="ef10d7edeee8b6887e957208bff9c135de88800b2aca3b63f20d736ced9b5be3"
GROUP=16


def definitions(root):
    p=root/"v2rollcallpool"/"sources.json"
    d=json.loads(p.read_bytes())
    assert d["items"]==signature(d["pool"])
    checks,rows,lock=freeze(d["pool"])
    assert signature(lock)==SEAL
    return checks,rows,lock


def provenance(root):
    tests,_,lock=definitions(root)
    folder=root/"v2wholeword"
    folder.mkdir(exist_ok=True)
    p=folder/"visibility.json"
    codec=alphabet(root)
    groups={k:{u["target"].lower() for u in rows if u["target"]} for k,rows in tests.items()}
    terms=set.union(*groups.values())
    lines={z for rows in tests.values() for u in rows for z in u["turns"]}
    settings=dict(deck=SEAL,code=digest(Path(__file__)),sources={
            k+str(seed):digest(q/"stream.u16") for seed,k,q in material(root)})
    if p.exists():
        assert json.loads(p.read_bytes())["settings"]==settings
        return
    views=[]
    for seed,course,q in material(root):
        src=q/"stream.u16"
        cfg=json.loads((q/"settings.json").read_bytes())
        tag=course+str(seed)
        assert cfg["sha256"]==settings["sources"][tag] and cfg["batch"]==16
        tape=np.memmap(src,dtype="<u2",mode="r").reshape(16,-1)
        found=Counter()
        phrases=Counter()
        n=0
        for row in tape:
            for role,text in unpack(row&4095,codec):
                found.update(v for v in re.findall("[a-z]+",text.lower()) if v in terms)
                if text in lines:
                    phrases[text]+=1
                n+=1
        for k,g in groups.items():
            messages={v for r in tests[k] for v in r["turns"]}
            views.append(dict(panel=k,seed=seed,course=course,turns=n,digest=settings["sources"][tag],
                      targets=len(g),overlap=len(set(found)&g),total=sum(found[x] for x in g),
                      messages=len(messages),exact=len(set(phrases)&messages)))
        print(tag,n,len(found),len(phrases),flush=True)
    store(p,dict(settings=settings,fields=views))


def currents(line):
    x=np.frombuffer(line.encode("ascii"),dtype=np.uint8).astype(np.int16)-32
    assert (x>=0).all() and (x<=94).all()
    return x


def batches(agents):
    return [currents(z) for z in agents]


def target(reader,records):
    ids=torch.zeros(len(records),STEPS,dtype=torch.long)
    for j,r in enumerate(records):
        if not r["target"]:
            continue
        k=reader.tokens(r["target"])+[3]
        assert 1<len(k)<=STEPS and reader.decode(k[:-1])==r["target"]
        ids[j,:len(k)]=torch.tensor(k)
    return ids


def proof(x):
    a=x.detach().cpu().contiguous().numpy()
    return sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def open_body(root,arm,i):
    return prepared(root,arm[4:]+str(i),arm[:4])


def sequence(port,turns):
    memory=[0]
    marks=[]
    for line in turns:
        ts,ix,spelling,extra=words(port,currents(line))
        memory.append(1)
        marks.append((np.asarray(ix)+len(memory),spelling,extra))
        memory.extend(ts)
        memory.append(3)
    memory.append(2)
    return memory,marks


def check_parent(reader,port):
    data=torch.tensor([[0,1,277,420,360,3,2],[0,1,39,8,2011,3,2]])
    a=reader.net
    first=a.initial(2)
    correct,known=a(data,first)
    got,prior,_=contacts(a,data,a.initial(2))
    assert torch.equal(correct[:,-1],got)
    assert state_distance(known,prior)==0.
    batch=["A red hat.","A day inside."]
    c,s=reader.advance([[0,1,*reader.tokens(m),3,2] for m in batch])
    rr=Region("local")
    h,z=hear(a,rr,port,batches(batch),None,True)
    assert torch.equal(c,h) and state_distance(s,z.parent)==0.
    return proof(h)


def pack_rows(reader,port,lines,alphabet):
    inputs=[sequence(port,row) for row in lines]
    width=max(len(x) for x,_ in inputs)
    fed=torch.tensor([[0]*(width-len(x))+x for x,_ in inputs])
    h,state,record=contacts(reader.net,fed,reader.net.initial(len(lines)))
    lengths=torch.zeros(len(inputs),TURNS,dtype=torch.long)
    grid=[]
    for i,(symbols,sites) in enumerate(inputs):
        assert len(sites)<=TURNS
        begin=width-len(symbols)
        for j,(at,word,feat) in enumerate(sites):
            lengths[i,TURNS-len(sites)+j]=len(at)
            grid.append(levels(record[i],begin+at,word,feat,alphabet))
    return torch.cat(grid,0),lengths,sum(len(x) for x,_ in inputs),h


class Tape:
    def __init__(self,voltages,counts,truth):
        self.values=voltages
        self.counts=counts
        self.goal=truth
        self.rows=counts.sum(-1)
        self.start=self.rows.cumsum(0)-self.rows
        assert counts.shape==(len(truth),TURNS)
        assert voltages.shape==(int(self.rows.sum()),FEATURE)
        assert torch.isfinite(voltages).all()

    def get(self,rows):
        n=self.rows[rows]
        offsets=torch.arange(int(n.max()))
        index=(self.start[rows,None]+offsets)[offsets<n[:,None]]
        return pack(self.values[index],self.counts[rows]),self.goal[rows]


@torch.no_grad()
def lessons(reader,port,rows):
    # The encoder accepts current letter arrays only. All target encoding
    # occurs after calculating the detached frozen current for every input.
    bot=check_parent(reader,port)
    corpus=[r["turns"] for r in rows]
    chunks=[]
    counts=[]
    contacts_seen=0
    alphabet=signs()
    worst=0.
    for j in range(0,len(rows),GROUP):
        lines=corpus[j:j+GROUP]
        x,s,n,h=pack_rows(reader,port,lines,alphabet)
        if j==0:
            # Remove other examples. No processing across the batch or
            # across the future is permitted.
            alone,b,_,only=pack_rows(reader,port,[lines[0]],alphabet)
            worst=max(float((x[:len(alone)]-alone).abs().max()),float((h[:1]-only).abs().max()))
            assert worst<.002 and torch.equal(s[:1],b)
        chunks.append(x)
        counts.append(s)
        contacts_seen+=n
        if (j+GROUP)%768==0:
            print("contacts",j+GROUP,contacts_seen,flush=True)
    data=torch.cat(chunks)
    sizes=torch.cat(counts)
    y=target(reader,rows)
    # Every requested value is a complete word in an earlier message.
    for r in rows:
        if r["target"]:
            assert any(r["target"] in re.findall("[A-Za-z]+",s) for s in r["turns"][:-1])
    obs=dict(episodes=len(rows),utterances=int(sizes.ne(0).sum()),words=len(data),
         body_contacts=contacts_seen,max_width=int(sizes.max()),maximum_reply=int((y>0).sum(1).max()),
         earlier=bot,drift=worst,tape=proof(data),lengths=proof(sizes),labels=proof(y))
    return Tape(data,sizes,y),obs


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    provenance(args.root)
