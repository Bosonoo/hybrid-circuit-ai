"""Post-fit current tracking. The observer cannot change write or read weights."""
import argparse
import json
from pathlib import Path
import random
import re
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature,store,digest,assign
import quarters_cases as q
from weft_cell import N,P,C,LIMIT,WORDS,TYPES,Binder,integrate
from weft_cases import fields
from weft_train import light,restore_model,FAMILIES,raw_weights

FACTORS=("values","lead","aside","edit","ask")
FRESH="11111"
OLD="00000"
SITES=(FRESH,OLD)+tuple("".join(str(int((i==j)^back)) for i in range(5))
                        for back in (0,1) for j in range(5))
NAMES=("ineligible","nobid","lost","address","weak","ready")
BATCH=12


def pairs(code):
    """A fixed held place and alternative in every contrast."""
    assert code in SITES
    g=random.Random(573109)
    u=random.Random(711649)
    r=random.Random(118037)
    pool,reserved=q.lists()
    for i in range(48):
        d=q.scene(g,reserved,i,True)
        main={k:u.choice(pool[k]) for k in q.KEYS}
        key=d["key"]
        other=u.choice([s for s in pool[key] if s!=main[key]])
        lead=r.randrange(4)
        aside=" ".join(r.sample(q.BACKDROP[:8],2))
        edit=r.randrange(3)
        ask=r.randrange(3)
        if code[0]=="0":
            d.update(actual=main,change=other)
        d["opening"]=q.LEADS[4+i%2 if code[1]=="1" else lead].format(**d["actual"])
        if code[2]=="0":
            d["background"]=aside
        if code[3]=="0":
            d["style"]=edit
        if code[4]=="0":
            d["question"]=ask
        for k in q.BRANCHES:
            yield q.render(d,k)


def layout():
    s={key:list(pairs(key)) for key in SITES}
    assert len(s)==12 and s[FRESH]==list(q.held())
    assert all(len(v)==192 for v in s.values())
    return s


def input_block(codec,block):
    rows=[fields(codec,d) for d in block]
    sequences=[torch.tensor(x) for x,p,e in rows]
    x=torch.nn.utils.rnn.pad_sequence(sequences,batch_first=True,padding_value=4)
    pos=torch.stack([torch.as_tensor(p) for x,p,e in rows]).long()
    return x,pos,[e for x,p,e in rows]


def truth(codec,block,encs,starts,patterns,code):
    """Locate the source after making the proposals. Never a policy input."""
    n=len(block)
    marks=torch.zeros(n,4,N)
    for i,(d,turns) in enumerate(zip(block,encs,strict=True)):
        j=(2 if d["delay"]<2 else 1) if d["branch"]=="change" else 0
        enc=turns[j]
        word=d["truth"]
        m=list(re.finditer(r"\b"+re.escape(word)+r"\b",codec.decode(enc.ids)))
        assert len(m)==1
        piece=[a for a,(b,c) in enumerate(enc.offsets) if c>m[0].start() and b<m[0].end()]
        t=N-len(enc.ids)+piece[0]
        if t<0 or len(piece)>=P or not starts[4*i+j,t]:
            continue
        ids=[enc.ids[h]+8 for h in piece]
        if codec.decode([h-8 for h in ids]).strip()!=word:
            continue
        ids+=[3]+[0]*(P-1-len(ids))
        if torch.equal(code[ids].flatten(),patterns[4*i+j,t]):
            marks[i,j,t]=1
    return marks


def trace(marks,vote,keep,read):
    """Exact share from a single occurrence through the convex bank update."""
    n=len(marks)
    assert torch.all(marks.sum((1,2))<=1)
    wrote=(vote*marks[:,:,None,:]).sum(-1)
    before=wrote.sum(1)
    left=torch.zeros_like(before)
    for j in range(4):
        left=wrote[:,j]+keep[:,j,:,0]*left
    power,slot=read[:,:WORDS].max(-1)
    got=left[torch.arange(n),slot]
    total=(read[:,:WORDS]*left).sum(1)
    good=marks.sum((1,2)).bool()
    write=before.max(1).values
    after=left.max(1).values
    assert (write+1e-5>=after).all() and (after+1e-5>=total).all()
    ok=(power>=LIMIT)&(got>.5)
    step=torch.zeros(n,dtype=torch.long)
    for cond in (good,write>.5,after>.5,ok,total>.5):
        good=cond&good
        step+=good.long()
    return torch.stack((step.float(),write,after,got,power,total),1)


def signals(binder,feat,n):
    v,k,weights=binder.proposal(*feat)
    return v.reshape(n,4,WORDS,N),k.reshape(n,4,WORDS,1),weights.reshape(n,4,-1)[:,-1]


def stream_check(actor,x,pos,feat,proposals):
    # Follow the exact causal, one-contact path on one held example.
    n=int(pos[0,-1,-1])+1
    z=None
    for j in range(n):
        _,z=actor(x[:1,j:j+1],z)
    hot,s,r,who,age=z[-1]
    assert not hot.any() and not who.any() and not age.any()
    vote,keep,weights=proposals
    written=feat[2][2].reshape(len(x),4,N,P*C)
    bank=written.new_zeros(1,WORDS,P*C)
    for j in range(4):
        bank=integrate(bank,vote[:1,j],keep[:1,j],written[:1,j])
    delta=max(float((a-b).abs().max()) for a,b in [(bank.flatten(1),s),(weights[:1],r)])
    assert delta<.0005,delta
    return delta


def sources():
    return {a:digest(Path(__file__).with_name(a+".py")) for a in
            ("swatch_run","weft_cases","weft_train","weft_cell","quarters_cases","typecase_cell")}


@torch.inference_mode()
def run(root,family,seed):
    torch.set_num_threads(1)
    actor,_,info=restore_model(root,family,seed,"paired")
    where=root/("v2weftfit"+family+str(seed))
    fitted=json.loads((where/"result.json").read_bytes())
    base=actor.net
    table={}
    for k in TYPES:
        b=Binder(k).eval()
        assign(where/(k+".f32"),b)
        assert raw_weights(b)==fitted["weights"][k]
        table[k]=b
    source=layout()
    dest=root/("v2swatch"+family+str(seed))
    dest.mkdir(exist_ok=True)
    cfg=dict(family=family,seed=seed,source=sources(),program=info,deck=signature(source),
            fitting=digest(where/"result.json"),weights=fitted["weights"],block=BATCH,limit=LIMIT,
            names=list(NAMES),factors=list(FACTORS),panels=list(SITES))
    path=dest/"settings.json"
    if path.is_file():
        assert json.loads(path.read_bytes())==cfg
    else:
        store(path,cfg)
    for site,rows in source.items():
        done=dest/(site+".json")
        if done.exists():
            assert json.loads(done.read_bytes())["settings"]==signature(cfg)
            continue
        t0=time.monotonic()
        out={k:[] for k in TYPES}
        error=0.
        for off in range(0,len(rows),BATCH):
            block=rows[off:off+BATCH]
            x,pos,encs=input_block(actor.codec,block)
            feat=light(base.body,(base.shape,base.code),x,pos)
            signals0={k:signals(net,feat,BATCH) for k,net in table.items()}
            if off==0 and site in (FRESH,OLD):
                error=stream_check(base,x,pos,feat,signals0["paired"])
            marks=truth(actor.codec,block,encs,feat[2][0],feat[2][2],base.code)
            for k,v in signals0.items():
                out[k].extend(trace(marks,*v).tolist())
        store(done,dict(settings=signature(cfg),site=site,rows=out,check=error,
                        seconds=time.monotonic()-t0,stamp=signature(rows)))
        print(family,seed,site,round(time.monotonic()-t0,2),round(error,7),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("family",choices=FAMILIES)
    ap.add_argument("seed",type=int,choices=(1,2,3))
    args=ap.parse_args()
    run(args.root,args.family,args.seed)
