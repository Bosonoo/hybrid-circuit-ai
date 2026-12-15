"""CW1. Locked new wording, matched colour rotations and all four questions."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import itertools
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_sequence import (TELL,EDIT,ASK,COLOURS,ANSWERS,REPEAT,TRAIN,common,utter,
                           code,pool,DECODE)
from cascade_data import ORDERS

SALT = 467231
EACH = 24
RESERVED = (
    ("{n} wants {c} today .","{n} chose the colour {c} .",
     "{c} is it for {n} .","today {n} likes {c} ."),
    ("actually {n} wants {c} instead .","{n} picked {c} instead .",
     "now the choice for {n} is {c} .","{n} changed the choice to {c} ."),
    ("which colour did {n} choose ?","what colour did {n} pick ?",
     "what does {n} want ?","what is the new choice for {n} ?"))
BOOK = (TELL,EDIT,ASK)
PANELS = ("S","D","C","W","T","U","A")
FAMILIES = ("S","D","C","W")
ALL = np.array(list(itertools.permutations(range(4))),dtype=np.int64)
COUNT = len(FAMILIES)*REPEAT*4*3
assert REPEAT%EACH==0 and REPEAT%24==0


@dataclass
class Batch:
    tell: np.ndarray
    query: np.ndarray
    names: np.ndarray
    y: np.ndarray
    changed: np.ndarray
    stale: np.ndarray
    order: np.ndarray


def normalized(s):
    return " ".join(re.findall("[a-z]+",s.replace("{n}","").replace("{c}","").lower()))


def exclude(book=RESERVED,seen=BOOK):
    train = set(normalized(t) for group in seen for t in group)
    test = [normalized(t) for group in book for t in group]
    assert not train.intersection(test) and len(set(test))==len(test)
    for j,group in enumerate(book):
        for text in group:
            assert text.count("{n}")==1 and text.count("{c}")==int(j!=2)
            assert text.endswith("?" if j==2 else ".")
            assert set(text.split())-{"{n}","{c}"}<=set(common())


def prepare(seed,kind,book=RESERVED,salt=SALT,offset=0):
    assert kind in FAMILIES
    r = np.random.default_rng([salt,seed,FAMILIES.index(kind)])
    lo = TRAIN+offset+((seed-1)*len(FAMILIES)+FAMILIES.index(kind))*REPEAT*4
    which = pool(TRAIN+offset+COUNT)[1][lo:lo+REPEAT*4].reshape(REPEAT,4)
    ending = ORDERS[r.permutation(REPEAT)%6]
    pos = r.permutation(REPEAT)%3
    previous = (ending[np.arange(REPEAT),pos]+1+r.permutation(REPEAT)%2)%3
    order = ALL[r.permutation(REPEAT)%24]
    phrases = book if kind=="W" else BOOK
    def forms(group):
        return [group[i] for i in r.permutation(REPEAT//EACH)%len(group)]
    style = [forms(phrases[0]) for _ in range(3)]+[forms(phrases[1]),forms(phrases[2])]
    return which,ending,pos,previous,order,style


@lru_cache(None)
def episodes(seed,panel,book=RESERVED,salt=SALT,offset=0):
    assert panel in PANELS and seed in (1,2,3)
    kind = panel if panel in FAMILIES else "C"
    width = 1 if kind=="S" else 3
    which,ending,pos,prev,order,forms = prepare(seed,kind,book,salt,offset)
    rows = np.arange(EACH)
    result = []
    for b in range(REPEAT//EACH):
        sl = slice(b*EACH,(b+1)*EACH)
        names = which[sl,:width+1]
        y = ending[sl,:width].copy()
        who = pos[sl]
        old = prev[sl]
        if panel=="A":
            y,old = (y+1)%3,(old+1)%3
        first = y.copy()
        if kind in ("C","W"):
            first[rows,who] = old
        history = [utter(forms[j][b],names[:,j],first[:,j]) for j in range(width)]
        if kind in ("C","W"):
            history.append(utter(forms[3][b],names[rows,who],y[rows,who]))
        q = np.stack([utter(forms[4][b],names[:,j]) for j in range(width+1)],axis=2)
        flow = order[sl] if panel=="U" else np.tile(np.arange(width+1),(EACH,1))
        result.append(Batch(np.concatenate(history),q,names,
                            np.column_stack((y,np.full(EACH,3))),who,old,flow))
    return result


def fingerprints(h,ep,panel):
    h.update(panel.encode())
    for v in (ep.tell,ep.query,ep.names,ep.y,ep.changed,ep.stale,ep.order):
        h.update(repr(v.shape).encode())
        h.update(v.astype("<i8").tobytes())
    h.update(repr((DECODE,24 if panel=="T" else 0)).encode())


def read_words(arr):
    names,ids = pool(TRAIN+COUNT)
    tokens = {v:k for k,v in common().items()}
    tokens.update(zip(ids,names,strict=True))
    return re.sub(" ([,?.])",r"\1"," ".join(tokens[i] for i in arr))


def verify(book=RESERVED,salt=SALT,offset=0):
    exclude(book)
    _,train_ids = pool()
    _,ids = pool(TRAIN+offset+COUNT)
    assert np.array_equal(train_ids,ids[:TRAIN])
    assert len(set(ids.tolist())|set(common().values()))==len(ids)+len(common())
    all_names = set()
    cs = [code(s) for s in COLOURS]
    for seed in (1,2,3):
        for p in PANELS:
            seq = episodes(seed,p,book,salt,offset)
            y = np.concatenate([e.y for e in seq])
            width = y.shape[1]-1
            assert np.all(y[:,-1]==3)
            for col in range(width):
                assert (np.bincount(y[:,col])==REPEAT//3).all()
            if p in ("C","W","A"):
                assert np.all(np.bincount(np.concatenate([e.changed for e in seq]))==REPEAT//3)
            if p=="U":
                where = np.concatenate([e.order for e in seq])
                assert all(((where==o).all(1)).sum()==REPEAT//24 for o in ALL)
            for b,e in enumerate(seq):
                raw,tell = e.query,e.tell
                assert (raw[-1]==code("?")).all()
                assert (tell[-1]==code(".")).all()
                assert (np.isin(raw,ids).sum(0)==1).all()
                assert np.array_equal(raw[np.isin(raw,ids)].reshape(EACH,width+1),e.names)
                assert np.count_nonzero((raw!=raw[:,:,:1]).any((1,2)))==1
                if p in FAMILIES:
                    names = set(e.names.ravel())
                    assert not names.intersection(all_names)
                    all_names.update(names)
                stops = np.where(tell[:,0]==code("."))[0]
                assert len(stops)==width+int(p not in ("D","S"))
                for j in range(EACH):
                    memory = {}
                    start = 0
                    for end in stops:
                        entry = tell[start:end,j]
                        assert len([v for v in entry if v in cs])==1
                        value, = [cs.index(v) for v in entry if v in cs]
                        name, = [v for v in entry if v in e.names[j]]
                        if name in memory:
                            assert memory[name]==e.stale[j] and name==e.names[j,e.changed[j]]
                            assert value!=memory[name]
                        memory[name] = value
                        start = end+1
                    assert [memory.get(v,3) for v in e.names[j]]==e.y[j].tolist()
                if p in ("T","U","A"):
                    ref = episodes(seed,"C",book,salt,offset)[b]
                    assert np.array_equal(e.query,ref.query)
                    if p=="A":
                        assert np.array_equal((ref.y[:,:3]+1)%3,e.y[:,:3])
                        assert np.array_equal(np.isin(tell,cs),tell!=ref.tell)
                    else:
                        assert np.array_equal(tell,ref.tell)
    print("Checked seven panels, balance, natural inputs, stale values and",len(all_names),"held names.")


if __name__=="__main__":
    verify()
    c = episodes(2,"C")[0]
    print(read_words(c.tell[:,0]))
    print(read_words(c.query[:,0,0]),ANSWERS[c.y[0,0]])
