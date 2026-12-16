"""R3Y. Equivalent input pairs and masks are training labels only."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic import (CODE,TERM,LEN,COPY,TOPIC,ABC,HOME,OUT,Listen,encode,save,
                   checksum,vocabulary,render,words,size)
from timed_words import unrelated,INTRO,CHANGE,TRAIN,PEOPLE,ROLES

STEPS,BATCH,LENGTH=1800,32,4
FOLLOW=(
    "Tell me the name again.", "What was the name?", "Say the name once more.",
    "What's the name?", "What was that name again?", "Who was it?", "What did I call them?",
    "Which name?", "Can I have the name again?", "Remind me of that name.",
    "And the name was?", "I missed the name.", "What is their name?",
    "What did I say the name was?", "Please repeat the name.", "Say it again.",
    "What were they called?", "Please tell me their name.", "Who did I mean?",
)
MORE=(
    "I call my {} {} now.", "My {} will go by {} now.", "Call my {} {} for short.",
    "My {} is {} from here on.", "I want to call my {} {} today.",
    "I'd say my {} is {} for now.", "Call my {} {} for me, please.",
    "The name I want for my {} is {} today.", "My {} is {} these days.",
)
LETTERS="abcdefghijklmnopqrstuvwxyz"


def nonsense(r):
    while True:
        term="".join(r.choices(LETTERS,k=r.randrange(3,8)))
        if term.capitalize() not in PEOPLE+list(map(str.capitalize,ROLES)):
            return term


def surfaces():
    r=random.Random(9341)
    # No access to the test or the underlying native model. These are all
    # raw practice phrases and a repeated sample of background utterances.
    forms=[f.format(role,person) for role in ROLES for person in PEOPLE[:24]
           for f in INTRO+CHANGE+MORE+TRAIN]
    return forms+list(FOLLOW)+[unrelated(r) for _ in range(6000)]


def wave(role,has_value):
    text=f"My {role}'s name is *." if has_value else f"What is my {role}'s name?"
    pattern=[COPY if c=="*" else ABC[c] for c in text]
    assert len(pattern)<LEN
    return pattern+[0]*(LEN-len(pattern))


def case(r):
    role=None
    for j in range(LENGTH):
        draw=r.random()
        if draw<.28:
            yield unrelated(r),0,TERM,[0]*LEN
            continue
        follow=draw<.49 and role is not None
        if not follow:
            role=r.choice(ROLES)
        tell=draw>.70
        pos=TERM
        if tell:
            name=r.choice(PEOPLE[:24]) if r.random()<.35 else nonsense(r).capitalize()
            if r.random()<.52:
                name=name.lower()
            q=r.choice(INTRO+CHANGE+MORE).format(role,name)
        elif follow:
            q=r.choice(FOLLOW)
        else:
            q=r.choice(TRAIN).format(role)
        # Random extra modifiers have no constant position. A word outside
        # the receptor vocabulary need not be a value.
        if not follow and r.random()<.42:
            fields=q.split(" ")
            spot=r.randint(0,max(0,len(fields)-2))
            fields.insert(spot,nonsense(r))
            q=" ".join(fields)
        if tell:
            pos=len(words(q))-1-words(q)[::-1].index(name)
            assert words(q)[pos]==name
        yield q,1,pos,wave(role,tell)


def batch(r,dev,net,h,n=BATCH):
    group=[x for _ in range(n) for x in case(r)]
    q,a,p,y=zip(*group)
    if h:
        h.update(json.dumps(group,separators=(",",":")).encode())
    _,ids,f=net.encode(encode(q,dev))
    return (ids,f),torch.tensor(a,device=dev,dtype=torch.float32),torch.tensor(p,device=dev),torch.tensor(y,device=dev)


def objective(net,item):
    (ids,f),a,p,y=item
    initial=f.new_zeros((len(a)//LENGTH,TOPIC))
    gate,pick,v,_=net(ids,f,initial,LENGTH)
    keep=F.binary_cross_entropy_with_logits(gate,a)
    word=F.cross_entropy(pick,p)
    token=F.cross_entropy(v.transpose(1,2),y,reduction="none")
    w=a[:,None]*(.12+.88*(y!=0))
    code=(token*w).sum()/w.sum().clamp_min(1)
    right=(gate>0)==a.bool()
    good=(v.argmax(-1)==y).all(-1)&(pick.argmax(-1)==p)
    return keep+word+2*code,(keep,word,code,right.sum(),(right & (good | (a==0))).sum())


def check(dev):
    keys=vocabulary(surfaces())
    vocab={t.lower() for s in surfaces() for t in words(s)}
    assert all(w.lower() not in vocab for w in PEOPLE[24:])
    n=[]
    for family in "CG":
        m=Listen(family,keys).to(dev)
        n.append(size(m))
        sample=batch(random.Random(17427),dev,m,None,n=4)
        loss,_=objective(m,sample)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        ids=encode(["Look at my pet.", "Say that once more."],dev)
        _,terms,features=m.encode(ids)
        state=torch.zeros(1,TOPIC,device=dev)
        left=m(terms,features,state,2)
        for i in range(2):
            step=m(terms[i:i+1],features[i:i+1],state,1)
            state=step[-1]
            for a,b in zip(step[:3],left[:3]):
                assert torch.allclose(a[0],b[i],atol=2.e-5)
    assert max(n)<min(n)*1.01
    print("training-only checks",n,len(keys)-1,flush=True)
    return keys


def train(tag,dev,keys,make=Listen,data=batch,code=CODE,updates=STEPS):
    seed=int(tag[-1])
    torch.manual_seed(947337+seed)
    r=random.Random(156325+seed)
    m=make(tag[0],keys).to(dev)
    start=checksum(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001)
    h=hashlib.blake2b(digest_size=16)
    curve=[]
    for j in range(1,updates+1):
        item=data(r,dev,m,h)
        loss,z=objective(m,item)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        if j==1 or j%25==0:
            gate,word,sound,switched,correct=z
            curve.append(dict(at=j,gate=gate.item(),copy=word.item(),wave=sound.item(),
                              switch_hits=switched.item(),complete=correct.item(),loss=loss.item()))
            if j==1 or j%300==0:
                print(tag,j,correct.item(),round(loss.item(),5),flush=True)
    end=checksum(m)
    assert end!=start and curve[-1]["at"]==updates
    dest=HOME/code
    dest.mkdir(exist_ok=True,parents=True)
    torch.save(m.cpu().state_dict(),dest/(tag+"_input.pt"))
    save(OUT/code/(tag+"_input.json"),dict(tag=tag,initial=start,final=end,practice=h.hexdigest(),
         steps=updates,batch=BATCH,history=LENGTH,parameters=size(m),vocab=len(keys)-1,curve=curve))


def restore(tag,dev,code=CODE,make=Listen):
    x=torch.load(HOME/code/(tag+"_input.pt"),weights_only=True,map_location="cpu")
    m=make(tag[0],x["known"])
    m.load_state_dict(x)
    ref=json.loads((OUT/code/(tag+"_input.json")).read_text())
    assert checksum(m)==ref["final"]
    return m.to(dev).eval().requires_grad_(False)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tags",nargs="*")
    cli.add_argument("--device",default="cpu")
    op=cli.parse_args()
    torch.set_num_threads(1)
    keys=check(op.device)
    for tag in op.tags:
        assert tag in {f+s for f in "CG" for s in "123"}
        train(tag,op.device,keys)
