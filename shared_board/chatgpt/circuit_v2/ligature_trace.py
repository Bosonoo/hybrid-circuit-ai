"""A laboratory measurement of the added contacts. Correct prefixes only for inspection."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ligature_cell import Ligature,THRESHOLD
from ligature_cases import NEW,NAMES,QUESTIONS,FILLER,invented,inspect,lock
from quarto_audit import sha,ALPHABET
from book_train import store

PHASES=("blank","before","bot","user","omit")
LINKS=("prefix","last","wrong")


def settings(t):
    return dict(lock=lock(),alphabet=ALPHABET,phases=list(PHASES),links=list(LINKS),pieces=inspect(t),
                code={x:sha(Path(__file__).with_name(x+".py")) for x in
                      ("ligature_cell","ligature_cases","ligature_trace")})


def feed(actor,state,tokens,skip=False):
    writes=terminations=0
    for contact in tokens:
        v=torch.full((24,),contact,dtype=torch.long)
        active=bool(state[-1][0,0]==1 and state[1][0].square().sum()>.5)
        _,new=actor.tick(v,state)
        end=active and not actor.join[contact]
        if active:
            writes+=1
            terminations+=int(end)
        if skip and end:
            new=(state[0],new[1],new[2])
        state=new
    return state,writes,terminations


def probe(a,t,state):
    ids=[[8+z for z in t.encode(s).ids] for s in NAMES]
    sequence=[[0]*(6-len(y))+[2]+y[:-1] for y in ids]
    contacts=torch.tensor(sequence)
    assert contacts.shape==(24,6)
    # Start a new response prefix with the old bank, leaving its contents alone.
    curr=a.silent(24)
    init=state[0].clone()
    for column in contacts.unbind(1):
        masked=column.masked_fill(column==0,3)
        light,curr=a.tick(masked,(state[0],curr[1],curr[2]))
        assert torch.equal(curr[0],init)
    true=torch.tensor([v[-1] for v in ids])
    expected=a.currents(light)
    assert a.join[true].all()
    data=[]
    similarity=light@a.values.T
    for i,u in enumerate(true.tolist()):
        v=int(true[i^1])
        chosen=int(expected[i].argmax())
        score=float(expected[i,u])
        donor=float(expected[i,v])
        strongest=float(expected[i,:].masked_fill(~a.join,-torch.inf).max())
        fire=float(similarity[i,u])
        stop=float(similarity[i,-1])
        second=expected[i].clone()
        second[u]=-torch.inf
        data.append(dict(i=i,length=len(ids[i]),correct=score,foil=donor,
                    against=score-donor,peak=strongest,top=int(chosen==u and score>second.max()),
                    positive=int(score>0.),beats=int(score>donor),activation=fire,
                    enough=int(fire>THRESHOLD),end=stop,blocked=int(stop>THRESHOLD),
                    hidden=int(score<=0 and fire>THRESHOLD),
                    norm=float(state[0][i].norm())))
    return data


def tokens(t,x):
    return [v+8 for v in t.encode(x).ids]


def trace(t,mode):
    a=Ligature(None,t).eval()
    a.mode=mode
    texts=[[0,1,*tokens(t,d["text"]),3] for key in NEW for d in invented(key)]
    blank=a.silent(24)
    start=blank
    width=max(map(len,texts))
    for x in torch.tensor([[0]*(width-len(v))+v for v in texts]).unbind(1):
        _,start=a.tick(x,start)
    assert start[1].count_nonzero()==0 and not start[2].any() and start[0].count_nonzero()>0
    filler=tokens(t,FILLER)
    user,n,e=feed(a,start,[1,*filler,3])
    bot,m,f=feed(a,start,[2,*filler,3])
    omit,r,g=feed(a,start,[1,*filler,3],True)
    assert (r,g)==(n,e) and m==f==0
    assert all(torch.equal(x,y) for x,y in zip(bot,start,strict=True))
    phases=dict(blank=blank,before=start,bot=bot,user=user,omit=omit)
    assert tuple(phases)==PHASES
    readings=[]
    for label,s in phases.items():
        for form in (-1,0,1):
            if form<0:
                o=s
            else:
                o,_,_=feed(a,s,[1,*tokens(t,QUESTIONS[0][form]),3])
            digest=sha256(o[0].numpy().tobytes()).hexdigest()
            rows=probe(a,t,o)
            readings.append(dict(mode=mode,phase=label,form=form,proof=digest,
                                writes=n,terminal=e,ticks=len(filler)+2,records=rows))
    return readings


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    p=root/"v2books/edition1/alphabet.json"
    assert sha(p)==ALPHABET
    t=Tokenizer.from_file(str(p))
    dest=root/"v2ligaturetrace"
    dest.mkdir(exist_ok=True)
    doc=dict(settings=settings(t),groups=[g for k in LINKS for g in trace(t,k)])
    f=dest/"result.json"
    if not f.exists():
        store(f,doc)
    assert json.loads(f.read_bytes())==doc


def emit():
    path=Path("v2ligaturetrace/result.json")
    if not (report.DATA/path).is_file():
        return
    data=report.read(path)
    tok=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    assert data["settings"]==settings(tok)
    groups=data["groups"]
    assert len(groups)==len(PHASES)*len(LINKS)*3
    lookup={(g["mode"],g["phase"],g["form"]):g for g in groups}
    items=[]
    totals=[]
    for (m,k,f),g in lookup.items():
        assert lookup[m,"before",f]["proof"]==lookup[m,"bot",f]["proof"]
        assert lookup["wrong",k,f]["proof"]==lookup["prefix",k,f]["proof"]
        rows=g["records"]
        before=lookup[m,"before",f]["records"]
        meta=dict(mode=m,phase=k,form=f)
        assert [x["i"] for x in rows]==list(range(24))
        totals.append(dict(**meta,threshold=THRESHOLD,ticks=g["ticks"],writes=g["writes"],
           terminal=g["terminal"],n=len(rows),**{z:sum(r[z] for r in rows) for z in
               ("positive","top","beats","enough","blocked","hidden")},
           lost=sum(int(a["positive"] and not b["positive"]) for a,b in zip(before,rows,strict=True)),
           regained=sum(int(not a["positive"] and b["positive"]) for a,b in zip(before,rows,strict=True)),
           **{"mean_"+z:float(np.mean([r[z] for r in rows])) for z in
               ("correct","foil","against","peak","activation","end","norm")},proof=g["proof"]))
        for r in rows:
            items.append(dict(**meta,**r))
    print("LIGATURE probe",len(totals),len(items))
    report.output("ligature_trace.csv",totals)
    report.output("ligature_trace_items.csv",items)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
