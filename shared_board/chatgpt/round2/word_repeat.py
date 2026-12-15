"""CW1R. Longer unchanged practice, or an edit with pauses and more questions."""
import argparse
import sys
from pathlib import Path
import os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_sequence import (BATCH,DECODE,PULSES,Trial,TELL,EDIT,ASK,lesson,physical,utter,pool,
                           unique,COLOURS,code)
from word_voltage import NAMES,make
from cascade_fit import fit,WORK
from pulse_starts import restore,load_json

STEPS = 28800
CONDITIONS = ("CW1R","CW1O")
PRACTICE = (
    TELL+("{n} likes the colour {c} .","{n} picked {c} today .",
          "today {n} wants the colour {c} .","{n} wants {c} .",
          "it is {c} for {n} .","for {n} the choice is {c} .",
          "today it is {c} for {n} .","{n} now chose {c} ."),
    EDIT+("{n} changed to the colour {c} .","actually {n} picked {c} .",
          "no , {n} now likes {c} .","for {n} it is now {c} .",
          "{n} chose {c} instead .","now make that {c} for {n} .",
          "actually the choice for {n} is {c} .","{n} now wants {c} instead ."),
    ASK+("what did {n} choose today ?","which colour does {n} like ?",
         "what did {n} pick ?","which colour does {n} want ?",
         "what is the colour for {n} ?","what colour did {n} choose ?",
         "what does {n} want today ?","what is the choice for {n} now ?"))


def revised(seed,step,n=BATCH):
    if step<3000:
        return lesson(seed,step,n)
    r = np.random.default_rng([271880,seed,step])
    rows = np.arange(n)
    k = (1,2,2,3,3,3,3,3,3,3,3,3)[int(r.integers(12))]
    edit = r.integers(4)!=0
    repeats = (0,0,1,2)[int(r.integers(4))] if step>=6000 else 0
    delay = int(r.integers(1,13)) if r.integers(3)==0 else 0
    names = pool()[1][unique(r,n,k+1)]
    colours = r.integers(3,size=(n,k))
    def style(j):
        table = PRACTICE[j]
        return table[int(r.integers(len(table)))]
    history = [utter(style(0),names[:,i],colours[:,i]) for i in range(k)]
    if edit:
        pos = r.integers(k,size=n)
        new = (colours[rows,pos]+r.integers(1,3,size=n))%3
        colours[rows,pos] = new
        history.append(utter(style(1),names[rows,pos],new))

    def empty(length):
        return np.zeros((length,n,PULSES),np.float32)
    bits = [physical(np.concatenate(history)),empty(delay)]
    for _ in range(repeats+1):
        ask = r.integers(k,size=n)
        ask[r.integers(4,size=n)==0] = k
        q = utter(style(2),names[rows,ask])
        bits.extend((physical(q),empty(DECODE)))
    y = np.where(ask==k,3,colours[rows,ask%k])
    x = np.concatenate(bits)
    return Trial(x,y,len(x)-DECODE-len(q),len(x)-DECODE-1)


def initial(arm,seed):
    name = arm+str(seed)
    stage = Path(__file__).resolve().parent
    path = stage/"CW1_starts_result.json"
    if not path.exists():
        path = stage/"results"/"CADx"/path.name
    src = Path(os.environ.get("PULSE_INITIAL",WORK/"native"/"CW1_init.npz"))
    return restore(make(arm,seed),name,src,load_json(path)[name]["second"])


def check():
    for n in NAMES:
        initial(n[0],int(n[1]))
    for seed in (1,2,3):
        seen = set()
        for i in (0,1,120,2999,3000,3001,5999,6000,28799,*range(19050,19130)):
            t = revised(seed,i)
            x = t.x
            lengths = np.linalg.norm(x,axis=2)
            assert np.all((lengths==0)|np.isclose(lengths,1.))
            assert len(x)-1-t.end==DECODE and not x[t.end+1:].any()
            b = (x>0).astype(np.int64) @ (1<<np.arange(PULSES))
            b[lengths==0] = -1
            needle = np.where(np.isin(b[t.start:,0],pool()[1]))[0]
            assert len(needle)==1 and (b[t.end]==code("?")).all()
            name = b[t.start+needle[0]]
            assert np.isin(name,pool()[1]).all()
            out = np.full(len(name),3)
            start = 0
            seen.add(int((b[:,0]==code("?")).sum()))
            cs = np.array([code(c) for c in COLOURS])
            for end in np.where(b[:,0]==code("."))[0]:
                line = b[start:end]
                whom, = line[np.isin(line[:,0],pool()[1])]
                what, = line[np.isin(line[:,0],cs)]
                assert np.isin(whom,pool()[1]).all() and np.isin(what,cs).all()
                out = np.where(whom==name,(what[:,None]==cs).argmax(1),out)
                start = end+1
            assert np.array_equal(t.y,out)
            assert np.array_equal(t.x,revised(seed,i).x)
        assert seen=={1,2,3}
        print(seed,"verified identical starts, final labels and multiple questions")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag",choices=CONDITIONS+("check",))
    p.add_argument("names",nargs="*")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a = p.parse_args()
    if a.tag=="check":
        check()
    else:
        assert a.names and set(a.names)<=set(NAMES)
        for n in a.names:
            fit(n,a.device,initial,a.tag,STEPS,revised if a.tag=="CW1R" else lesson,NAMES)
