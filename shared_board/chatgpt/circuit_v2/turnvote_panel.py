"""TURNVOTE. Signed judgments are calculated from one projection per observed piece."""
import sys
from pathlib import Path
import numpy as np
import json
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnvote_cases as cases
import lastclause_scores as reference
from turnvote_cases import old,signature

LOCK="f4e9a5db1171129fb6b44b885678f68d938cb64096348b67cbdaea81aa396113"
IDPATH=reference.ROOT/"turnvote_synthetic_ids.json"
BASE=reference.ROOT/"lastclause_synthetic_ids.json"


def alphabet():
    return json.loads(BASE.read_bytes())["alphabet"]


def corpus():
    return sorted(set(dict(cases.course()))|set(cases.hold()))


def calibrate(h):
    from tokenizers import Tokenizer
    path=h/"v2books/edition1/alphabet.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==alphabet()
    codec=Tokenizer.from_file(str(path))
    assert cases.lock()==LOCK
    board=dict(lesson=LOCK,alphabet=alphabet(),sequences=[
        [x+8 for x in codec.encode(s).ids] for s in corpus()])
    data=json.dumps(board,separators=(",",":"))+"\n"
    assert len(data)<940000
    if not IDPATH.exists():
        with IDPATH.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(data)
    assert IDPATH.read_text(encoding="utf8")==data
    return tape()


def tape():
    data=json.loads(IDPATH.read_bytes())
    assert data["lesson"]==cases.lock()==LOCK and data["alphabet"]==alphabet()
    ids=dict(zip(corpus(),data["sequences"],strict=True))
    assert all(seq and min(seq)>=8 and max(seq)<4096 for seq in ids.values())
    for board in (reference.src.tape(),dict(zip(old.contents(),json.loads(BASE.read_bytes())["sequences"],strict=True))):
        assert all(board[k]==ids[k] for k in set(board)&set(ids))
    assert not {tuple(ids[x])for x in cases.hold()} & {tuple(ids[x])for x,_ in cases.course()}
    return ids


def overlap(ids):
    source={tuple(sorted(ids[x]))for x,_ in cases.course()}
    return dict(held_sorted=sum(tuple(sorted(ids[q])) in source for q in cases.hold()),
       same_sorted=sum(sorted(ids[y])==sorted(ids[n]) for y,n in cases.blind()),
       same_words=sum(cases.equal(q) for q in cases.blind()),steps=max(map(len,ids.values())))


def counts(v):
    table={}
    out=[]
    def label(group,j,tail,twin,x,y=""):
        pos=float(v[x])
        neg=float(v[y]) if y else 0.
        out.append(dict(group=group,j=j,tail=tail,equal=twin,pro=pos,con=neg,
                   yes=int(pos>0),no=int(neg<=0),pair=int(pos>0>=neg) if y else int(pos<=0),twin=int(bool(y))))
    for group,deck,end in (("blind",cases.blind(),cases.SUFFIX),("prior",old.tests(),old.EXTRA)):
        for j,(x,y) in enumerate(deck):
            for k,e in enumerate(end):
                label(group,j,k,int(cases.equal((x,y))),x+e,y+e)
        seq=[q for q in out if q["group"]==group]
        ok=lambda index:int(all(w["pair"] for w in seq if w["j"]==index))
        table[group]=sum(ok(z) for z in range(96))
        table[group+"_order"]=sum(ok(z) for z,t in enumerate(deck) if cases.equal(t))
        table[group+"_one"]=sum(x["pair"] for x in seq if x["tail"]==0)
        table[group+"_change"]=sum(x["yes"] for x in seq)
        table[group+"_keep"]=sum(x["no"] for x in seq)
    for j,(g,x,y) in enumerate(old.prior()):
        label(g,j,0,int(cases.equal((x,y))),x,y)
    for g in ("long","short"):
        table[g]=sum(x["pair"] for x in out if x["group"]==g)
    for group,deck in (("retraction",[x+old.UNDO for x,_ in old.tests()]),
           ("neutral",list(old.IDLE)+list(cases.OTHER)),("ordinary",cases.ordinary())):
        table[group]=sum(v[x]<=0 for x in deck)
        for j,x in enumerate(deck):
            label(group,j,0,0,x)
    return {k:int(n) for k,n in table.items()},out


def gate(a,sorted_control,prior):
    return int(a["blind"]>=max(72,sorted_control["blind"]+12) and a["blind_order"]>=36 and
       a["prior"]>=60 and a["long"] and a["short"]>=6 and a["retraction"]>=80 and
       all(a[k]>=prior[k] for k in ("ordinary","neutral")))


def analyse(ids,values):
    assert len(values)==len(cases.hold()) and np.isfinite(values).all() and np.abs(values).max()<=1.
    return counts(dict(zip(cases.hold(),map(float,values),strict=True)))
